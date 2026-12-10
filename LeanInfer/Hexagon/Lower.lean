import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Spec
import LeanInfer.Contracts.VtcmMoe
import LeanInfer.Contracts.DeltaNet
import LeanInfer.Contracts.QsaFlash
import LeanInfer.Hexagon.ABI
import LeanNative.Backend.LLVMAst

namespace LeanInfer.Hexagon

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
open LeanInfer.Contracts
open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

/-- Decidable check corresponding 1-to-1 to `AllowedCDSPInstr m ins`. -/
def isAllowedCDSPInstr (m : LLVMModule) : LLVMInstr → Bool
  | .alloca .. => false
  | .call _ retTy callee args _ =>
    let argTys := args.map Prod.fst
    let internalOk := m.fns.any fun fn =>
      fn.name == callee && fn.retTy == retTy && fn.params.map (·.ty) == argTys
    let externOk := m.externs.any fun ext =>
      ext.name == callee && ext.retTy == retTy && ext.paramTys == argTys
    internalOk || externOk
  | _ => true

private def hasNoDupStrings : List String → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && hasNoDupStrings xs

/-- Executable freestanding admission gate for Hexagon CDSP (`v79`/`v81`) `LLVMModule`s.
    Equivalent 1-to-1 with `FreestandingCDSPModuleSound target allowedExterns m`. -/
def isFreestandingHexagonModule
    (target : TargetProfile := TargetProfile.sm8750HexagonV79)
    (allowedExterns : List LLVMExtern := cdspLeafExterns)
    (m : LLVMModule) : Bool :=
  (m.triple == target.llvmTriple) &&
  (m.dataLayout == target.llvmDataLayout) &&
  m.globals.isEmpty &&
  hasNoDupStrings (m.externs.map (·.name)) &&
  m.externs.all (fun ext => allowedExterns.contains ext) &&
  m.fns.all fun fn =>
    fn.blocks.all fun blk =>
      blk.body.all (isAllowedCDSPInstr m)

private def i32Op (n : Nat) : Operand :=
  .constInt .i32 (BitVec.ofNat 32 n)

private def i32NegOne : Operand :=
  .constInt .i32 (BitVec.ofInt 32 (-1))

private def vtcmSliceReg (arena : SramArenaPlan) (s : SramSlice) : String :=
  if s == arena.dmaPingA then "ping_a_ptr" else "pong_b_ptr"

private def emitPingPongStepInstrs
    (arena : SramArenaPlan)
    (mTokens hiddenDim expertIntermDim expertBytes : Nat)
    (step : DmaPingPongStep) : List LLVMInstr :=
  let computeReg := vtcmSliceReg arena step.computeReadSlice
  let dmaWriteReg := vtcmSliceReg arena step.dmaWriteSlice
  -- 1. Fence/Wait on `step.waitDmaChannel` (guaranteeing `computeReg` DMA completed) AND
  --    if `step.prefetchSlot? = some nextSlot`, submit async prefetch into `dmaWriteReg`.
  let dmaFenceAndPrefetch : LLVMInstr :=
    match step.prefetchSlot?, step.prefetchChannel? with
    | some nextSlot, some nextCh =>
      .call none .void "linfer_vtcm_dma_transfer" [
        (.ptr 0, .reg dmaWriteReg),
        (.ptr 0, .reg "bank_base"),
        (.int .i32, i32Op (nextSlot * expertBytes)),
        (.int .i32, i32Op expertBytes),
        (.int .i32, i32Op 0),
        (.int .i32, i32Op nextCh),
        (.int .i32, i32Op step.waitDmaChannel)
      ] .ccc
    | _, _ =>
      -- Final active expert: wait-only barrier (`submit_channel = -1`) on `step.waitDmaChannel`
      .call none .void "linfer_vtcm_dma_transfer" [
        (.ptr 0, .reg computeReg),
        (.ptr 0, .reg "bank_base"),
        (.int .i32, i32Op 0),
        (.int .i32, i32Op 0),
        (.int .i32, i32Op 0),
        (.int .i32, i32NegOne),
        (.int .i32, i32Op step.waitDmaChannel)
      ] .ccc
  -- 2. Execute HMX super-tile GEMM reading exclusively `computeReg` while DMA fills `dmaWriteReg`
  let hmxCompute : LLVMInstr :=
    .call none .void "linfer_hmx_gemm_qtile" [
      (.ptr 0, .reg "norm_out_ptr"),
      (.ptr 0, .reg computeReg),
      (.ptr 0, .reg "scratch_ptr"),
      (.int .i32, i32Op mTokens),
      (.int .i32, i32Op expertIntermDim),
      (.int .i32, i32Op hiddenDim),
      (.int .i32, i32Op expertIntermDim),
      (.int .i32, i32Op 2),
      (.int .i32, i32Op (if step.stepIdx == 0 then 0 else 1))
    ] .ccc
  [dmaFenceAndPrefetch, hmxCompute]

/-- Fail-closed freestanding Hexagon CDSP fused layer-step `LLVMModule` emitter.
    Validates batch/activation capacity, expert tile DMA slot fit, and signed `i32` (`< 2^31`)
    pointer/offset bounds before emitting:
    1. Non-destructive `(1+w)` RMSNorm + FWHT (`act_ptr -> norm_out_ptr`),
    2. Prologue async DMA loading expert slot 0 into `arena.prologueLoadSlice` (`dmaPingA`),
    3. Every step of `arena.pingPongSteps` with explicit `waitDmaChannel` barrier + complementary
       async prefetch + HMX GEMM (`0` `.alloca`, `0` hosted runtime calls). -/
def lowerFusedLayerModule
    (target : TargetProfile)
    (arena : SramArenaPlan)
    (batch : MicroBatch)
    (hiddenDim residualStreams expertIntermDim expertBytes : Nat) : Option LLVMModule :=
  let mTokens := batch.tokens
  let i32Max := 2147483647
  let reqActBytes := mTokens * residualStreams * hiddenDim * 2
  let maxExpertOff := arena.numActiveExperts * expertBytes
  if !batch.isWellFormed ||
     hiddenDim == 0 || residualStreams == 0 || expertIntermDim == 0 || expertBytes == 0 ||
     arena.pingPongSteps.isEmpty ||
     reqActBytes > arena.activationResidual.byteLen ||
     hiddenDim * mTokens * 2 > arena.qsaScratchAndRouter.byteLen ||
     expertBytes > arena.dmaPingA.byteLen ||
     expertBytes > arena.dmaPongB.byteLen ||
     arena.totalBytes > target.sramBytes ||
     arena.totalBytes > i32Max ||
     maxExpertOff > i32Max ||
     arena.activationResidual.endOffset > arena.totalBytes ||
     arena.dmaPingA.endOffset > arena.totalBytes ||
     arena.dmaPongB.endOffset > arena.totalBytes ||
     arena.deltaNetState.endOffset > arena.totalBytes ||
     arena.qsaScratchAndRouter.endOffset > arena.totalBytes ||
     arena.prologueLoadSlice != arena.dmaPingA ||
     !(arena.pingPongSteps.all fun s =>
       (s.computeReadSlice == arena.dmaPingA || s.computeReadSlice == arena.dmaPongB) &&
       (s.dmaWriteSlice == arena.dmaPingA || s.dmaWriteSlice == arena.dmaPongB) &&
       s.computeReadSlice != s.dmaWriteSlice) then
    none
  else
    let gepVtcm (off : Nat) (dst : String) : LLVMInstr :=
      .getelementptr dst true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op off)] 0
    let normOutOff := arena.qsaScratchAndRouter.offset
    let gemmOutOff := arena.qsaScratchAndRouter.offset + alignUp (mTokens * hiddenDim * 2) target.tileAlignBytes
    if gemmOutOff + mTokens * expertIntermDim * 4 > arena.qsaScratchAndRouter.endOffset then
      none
    else
      let prologueReg := vtcmSliceReg arena arena.prologueLoadSlice
      let headerInstrs : List LLVMInstr := [
        gepVtcm arena.activationResidual.offset "act_ptr",
        gepVtcm arena.dmaPingA.offset           "ping_a_ptr",
        gepVtcm arena.dmaPongB.offset           "pong_b_ptr",
        gepVtcm arena.deltaNetState.offset      "state_ptr",
        gepVtcm normOutOff                      "norm_out_ptr",
        gepVtcm gemmOutOff                      "scratch_ptr",
        -- Non-destructive `(1+w)` RMSNorm + 11-stage HVX FWHT (`act_ptr` preserved for residual!)
        .call none .void "linfer_hvx_rmsnorm_fwht" [
          (.ptr 0, .reg "act_ptr"),
          (.ptr 0, .reg "norm_out_ptr"),
          (.ptr 0, .reg "norm_weight_ptr"),
          (.ptr 0, .reg "scratch_ptr"),
          (.int .i32, i32Op mTokens),
          (.int .i32, i32Op hiddenDim),
          (.int .i32, i32Op 1),
          (.int .i32, i32Op 3)
        ] .ccc,
        -- Prologue DMA: submit expert slot 0 into `dmaPingA` on `prologueChannel` (`wait = -1`)
        .call none .void "linfer_vtcm_dma_transfer" [
          (.ptr 0, .reg prologueReg),
          (.ptr 0, .reg "bank_base"),
          (.int .i32, i32Op 0),
          (.int .i32, i32Op expertBytes),
          (.int .i32, i32Op 0),
          (.int .i32, i32Op arena.prologueChannel),
          (.int .i32, i32NegOne)
        ] .ccc
      ]
      let stepInstrs :=
        arena.pingPongSteps.flatMap (emitPingPongStepInstrs arena mTokens hiddenDim expertIntermDim expertBytes)
      let fn : LLVMFn := {
        name := "linfer_cdsp_fused_layer_step"
        retTy := .int .i32
        params := [
          { name := "vtcm_base",       ty := .ptr 0 },
          { name := "bank_base",       ty := .ptr 0 },
          { name := "norm_weight_ptr", ty := .ptr 0 }
        ]
        blocks := [{
          label := "entry"
          body  := headerInstrs ++ stepInstrs
          term  := .ret (some (.int .i32, i32Op 0))
        }]
      }
      some {
        dataLayout := target.llvmDataLayout
        triple     := target.llvmTriple
        globals    := []
        externs    := [
          cdspLeafExterns[0]!,
          cdspLeafExterns[1]!,
          cdspLeafExterns[7]!
        ]
        fns        := [fn]
      }

/-- Closed ABI of the pre-routed ping-pong kernel. `linfer_hvx_moe_route_topk` is not among
    them: expert ids arrive as a static schedule. `router_w` is the pre-routed per-expert
    weight vector consumed by `linfer_hvx_hc_weighted_accum`, not a call to the router. -/
def moeExterns : List LLVMExtern := [
  cdspLeafExterns[7]!,
  cdspLeafExterns[0]!,
  cdspLeafExterns[1]!,
  cdspLeafExterns[3]!,
  cdspLeafExterns[4]!
]

/-- Round `n` up to the next multiple of 128 (HVX / VTCM alignment). -/
def alignUp128 (n : Nat) : Nat :=
  ((n + 127) / 128) * 128

/-- BF16 byte footprints, scaled by `cfg.maxBatchTokens` and rounded up to 128 B.
    `elemBytes = 2`. -/
def moeActFootprint (cfg : MoePingPongConfig) (hiddenDim intermDim : Nat) : Nat × Nat × Nat × Nat × Nat :=
  let elemBytes : Nat := 2
  let actBytes := alignUp128 (cfg.maxBatchTokens * hiddenDim * elemBytes)
  let scratchBytes := alignUp128 (cfg.maxBatchTokens * max hiddenDim intermDim * elemBytes)
  let gateBytes := alignUp128 (cfg.maxBatchTokens * intermDim * elemBytes)
  let upBytes := alignUp128 (cfg.maxBatchTokens * intermDim * elemBytes)
  let downBytes := alignUp128 (cfg.maxBatchTokens * hiddenDim * elemBytes)
  (actBytes, scratchBytes, gateBytes, upBytes, downBytes)

def moeSlotReg (cfg : MoePingPongConfig) (slot : MoeRegion) : String :=
  if slot == cfg.slotA then "slot_a" else "slot_b"

/-- DDR bank of expert `e` starts at `e * expertWeightBytes` and is `expertWeightBytes` long.
    `linfer_vtcm_dma_transfer` must finish `wait_channel` before returning: the following
    `emitMoeCompute` reads `computeSlot` and that wait is what makes the slot ready.
    Epilogue (`some _, none`) is wait-only: `byte_len = 0`, `submit_channel = -1`. -/
def emitMoeDma (cfg : MoePingPongConfig) (step : MoeScheduleStep) : List LLVMInstr :=
  match step.compute?, step.prefetch? with
  | none, some expert0 =>
    [.call none .void "linfer_vtcm_dma_transfer" [
      (.ptr 0, .reg (moeSlotReg cfg step.prefetchSlot)), (.ptr 0, .reg "bank_base"),
      (.int .i32, i32Op (expert0 * cfg.expertWeightBytes)),
      (.int .i32, i32Op cfg.expertWeightBytes),
      (.int .i32, i32Op 0), (.int .i32, i32Op step.submitChannel), (.int .i32, i32NegOne)
    ] .ccc]
  | some _, some expertNext =>
    [.call none .void "linfer_vtcm_dma_transfer" [
      (.ptr 0, .reg (moeSlotReg cfg step.prefetchSlot)), (.ptr 0, .reg "bank_base"),
      (.int .i32, i32Op (expertNext * cfg.expertWeightBytes)),
      (.int .i32, i32Op cfg.expertWeightBytes),
      (.int .i32, i32Op 0), (.int .i32, i32Op step.submitChannel),
      (.int .i32, i32Op step.waitChannel)
    ] .ccc]
  | some _, none =>
    [.call none .void "linfer_vtcm_dma_transfer" [
      (.ptr 0, .reg (moeSlotReg cfg step.computeSlot)), (.ptr 0, .reg "bank_base"),
      (.int .i32, i32Op 0), (.int .i32, i32Op 0),
      (.int .i32, i32Op 0), (.int .i32, i32NegOne), (.int .i32, i32Op step.waitChannel)
    ] .ccc]
  | none, none => []

def emitMoeCompute (hiddenDim intermDim : Nat) (weights : String) (compute? : Option Nat) :
    List LLVMInstr :=
  match compute? with
  | none => []
  | some _ =>
    [ .call none .void "linfer_hvx_rmsnorm_fwht" [
        (.ptr 0, .reg "act"), (.ptr 0, .reg "scratch"), (.ptr 0, .reg "norm_w"),
        (.ptr 0, .reg "scratch"), (.int .i32, i32Op 1), (.int .i32, i32Op hiddenDim),
        (.int .i32, i32Op 1), (.int .i32, i32Op 3)
      ] .ccc
    , .call none .void "linfer_hmx_gemm_qtile" [
        (.ptr 0, .reg "scratch"), (.ptr 0, .reg weights), (.ptr 0, .reg "gate"),
        (.int .i32, i32Op 1), (.int .i32, i32Op intermDim), (.int .i32, i32Op hiddenDim),
        (.int .i32, i32Op intermDim), (.int .i32, i32Op 2), (.int .i32, i32Op 0)
      ] .ccc
    , .call none .void "linfer_hmx_gemm_qtile" [
        (.ptr 0, .reg "scratch"), (.ptr 0, .reg weights), (.ptr 0, .reg "up"),
        (.int .i32, i32Op 1), (.int .i32, i32Op intermDim), (.int .i32, i32Op hiddenDim),
        (.int .i32, i32Op intermDim), (.int .i32, i32Op 2), (.int .i32, i32Op 0)
      ] .ccc
    , .call none .void "linfer_hvx_swiglu_fwht" [
        (.ptr 0, .reg "gate"), (.ptr 0, .reg "up"), (.ptr 0, .reg "scratch"),
        (.ptr 0, .reg "scratch"), (.int .i32, i32Op 1), (.int .i32, i32Op intermDim),
        (.int .i32, i32Op 1)
      ] .ccc
    , .call none .void "linfer_hmx_gemm_qtile" [
        (.ptr 0, .reg "scratch"), (.ptr 0, .reg weights), (.ptr 0, .reg "down"),
        (.int .i32, i32Op 1), (.int .i32, i32Op hiddenDim), (.int .i32, i32Op intermDim),
        (.int .i32, i32Op hiddenDim), (.int .i32, i32Op 2), (.int .i32, i32Op 0)
      ] .ccc
    , .call none .void "linfer_hvx_hc_weighted_accum" [
        (.ptr 0, .reg "act"), (.ptr 0, .reg "down"), (.ptr 0, .reg "router_w"),
        (.int .i32, i32Op 1), (.int .i32, i32Op hiddenDim), (.int .i32, i32Op 1)
      ] .ccc]

def emitMoeStep (cfg : MoePingPongConfig) (hiddenDim intermDim : Nat) (step : MoeScheduleStep) :
    List LLVMInstr :=
  emitMoeDma cfg step ++
    emitMoeCompute hiddenDim intermDim (moeSlotReg cfg step.computeSlot) step.compute?

/-- Pre-routed ping-pong body. Expert ids are the schedule; this function does not call
    `linfer_hvx_moe_route_topk`. `router_w` is the pre-routed expert-weight vector passed to
    `linfer_hvx_hc_weighted_accum`.
    Scratch GEPs are byte offsets (`i8`), 128 B aligned, scaled by `cfg.maxBatchTokens`:
    `act`, then `scratch`, `gate`, `up`, `down`. -/
def moePingPongFn (cfg : MoePingPongConfig) (steps : List MoeScheduleStep)
    (hiddenDim intermDim : Nat) : LLVMFn :=
  let (actBytes, scratchBytes, gateBytes, upBytes, _) := moeActFootprint cfg hiddenDim intermDim
  { name := "linfer_cdsp_moe_pingpong"
    retTy := .int .i32
    params := [
      { name := "vtcm_base", ty := .ptr 0 },
      { name := "bank_base", ty := .ptr 0 },
      { name := "norm_w", ty := .ptr 0 },
      { name := "router_w", ty := .ptr 0 }
    ]
    blocks := [{
      label := "entry"
      body := [
        .getelementptr "slot_a" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.slotABase)] 0,
        .getelementptr "slot_b" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.slotBBase)] 0,
        .getelementptr "act" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.actScratchBase)] 0,
        .getelementptr "scratch" true (.int .i8) (.reg "act") [(.i32, i32Op actBytes)] 0,
        .getelementptr "gate" true (.int .i8) (.reg "scratch") [(.i32, i32Op scratchBytes)] 0,
        .getelementptr "up" true (.int .i8) (.reg "gate") [(.i32, i32Op gateBytes)] 0,
        .getelementptr "down" true (.int .i8) (.reg "up") [(.i32, i32Op upBytes)] 0
      ] ++ steps.flatMap (emitMoeStep cfg hiddenDim intermDim)
      term := .ret (some (.int .i32, i32Op 0))
    }] }

/-- Lower a validated ping-pong schedule to freestanding calls of the closed CDSP ABI.
    Builds the schedule itself, so an unvalidated `cfg` or an unvalidated id list cannot be
    lowered. Refuses empty schedules, non-positive dims, signed-`i32` overflow of a dim or of
    `numExperts * expertWeightBytes` (the DDR bank offset), and a BF16 scratch footprint that
    does not fit in `cfg.actScratchBytes`. One function, no `alloca`, no globals. -/
def lowerMoePingPongModule (target : TargetProfile) (cfg : MoePingPongConfig)
    (expertIds : List Nat) (hiddenDim intermDim : Nat) : Option LLVMModule :=
  match buildMoePingPongSchedule cfg expertIds with
  | none => none
  | some steps =>
    let i32Max := 2147483647
    let (actBytes, scratchBytes, gateBytes, upBytes, downBytes) :=
      moeActFootprint cfg hiddenDim intermDim
    let scratchSum := actBytes + scratchBytes + gateBytes + upBytes + downBytes
    if steps.isEmpty || !decide cfg.valid || hiddenDim == 0 || intermDim == 0 ||
        hiddenDim > i32Max || intermDim > i32Max ||
        cfg.numExperts * cfg.expertWeightBytes > i32Max ||
        scratchSum > cfg.actScratchBytes then
      none
    else
      some {
        dataLayout := target.llvmDataLayout
        triple := target.llvmTriple
        globals := []
        externs := moeExterns
        fns := [moePingPongFn cfg steps hiddenDim intermDim]
      }

/-- Closed ABI of the chunked Gated DeltaNet kernel. -/
def deltaNetExterns : List LLVMExtern := [
  cdspLeafExterns[5]!
]

/-- One freestanding call of `linfer_hmx_deltanet_chunk`.
    The four VTCM regions are byte GEPs from `vtcm_base` (`state_1mb`, `conv_state`, `qkv_z_ab`,
    `attn_out`). `conv_a_dt_norm_w` and `tree_parent_idx` are parameters, not VTCM slices.
    `chunkTokens` sizes the chunk. The host fills `tree_parent_idx` only after
    `planDeltaNetChunk cfg layerIdx parents` succeeds (`deltanet_plan_causal`,
    `layerIdx < numLayers`) and DMAs that layer's state to `vtcm_base + stateBase`. -/
def deltaNetChunkFn (cfg : DeltaNetVtcmConfig) (chunkTokens : Nat) : LLVMFn :=
  { name := "linfer_cdsp_deltanet_chunk"
    retTy := .int .i32
    params := [
      { name := "vtcm_base", ty := .ptr 0 },
      { name := "conv_a_dt_norm_w", ty := .ptr 0 },
      { name := "tree_parent_idx", ty := .ptr 0 }
    ]
    blocks := [{
      label := "entry"
      body := [
        .getelementptr "state_1mb" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.stateBase)] 0,
        .getelementptr "conv_state" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.convStateBase)] 0,
        .getelementptr "qkv_z_ab" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.qkvScratchBase)] 0,
        .getelementptr "attn_out" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.attnOutBase)] 0,
        .call none .void "linfer_hmx_deltanet_chunk" [
          (.ptr 0, .reg "state_1mb"),
          (.ptr 0, .reg "conv_state"),
          (.ptr 0, .reg "qkv_z_ab"),
          (.ptr 0, .reg "conv_a_dt_norm_w"),
          (.ptr 0, .reg "attn_out"),
          (.ptr 0, .reg "tree_parent_idx"),
          (.int .i32, i32Op chunkTokens),
          (.int .i32, i32Op cfg.numValHeads),
          (.int .i32, i32Op cfg.numQkHeads),
          (.int .i32, i32Op cfg.headDim)
        ] .ccc
      ]
      term := .ret (some (.int .i32, i32Op 0))
    }] }

/-- Lower one DeltaNet chunk of `chunkTokens`.
    Refuses an invalid `cfg`, `chunkTokens = 0`, a chunk past `maxChunkTokens`, or a VTCM /
    dimension / chunk length that does not fit in a signed `i32`. Does not take `layerIdx` or
    `tree_parent_idx`: the host must accept `planDeltaNetChunk cfg layerIdx parents` (causal,
    `layerIdx < numLayers`) before it writes that buffer and DMAs the layer state. One function,
    no `alloca`, no globals. -/
def lowerDeltaNetChunkModule (target : TargetProfile) (cfg : DeltaNetVtcmConfig)
    (chunkTokens : Nat) : Option LLVMModule :=
  let i32Max := 2147483647
  if !decide cfg.valid || !(1 ≤ chunkTokens) || !(chunkTokens ≤ cfg.maxChunkTokens) ||
      cfg.vtcmTotalBytes > i32Max ||
      cfg.stateBytes > i32Max || cfg.convStateBytes > i32Max ||
      cfg.qkvScratchBytes > i32Max || cfg.attnOutBytes > i32Max ||
      cfg.numValHeads > i32Max || cfg.numQkHeads > i32Max || cfg.headDim > i32Max ||
      chunkTokens > i32Max then
    none
  else
    some {
      dataLayout := target.llvmDataLayout
      triple := target.llvmTriple
      globals := []
      externs := deltaNetExterns
      fns := [deltaNetChunkFn cfg chunkTokens]
    }

/-- Closed ABI of the block-4 QSA FlashAttention kernel. -/
def qsaExterns : List LLVMExtern := [
  cdspLeafExterns[6]!
]

/-- One freestanding call of `linfer_hvx_qsa_block4_flash`.
    The four VTCM regions are byte GEPs from `vtcm_base` (`vtcm_q_and_gate`, `vtcm_kv_new`,
    `vtcm_scratch`, `vtcm_attn_out`). `ddr_kv_cache`, `cos_sin_qk_norm`, `active_blocks`, and
    `tree_mask` are parameters. The host fills `active_blocks` and `tree_mask` only after
    `planQsaStep` succeeds. -/
def qsaFlashFn (cfg : QsaVtcmConfig) (batchTokens kvSeqLen activeBlockCount : Nat) : LLVMFn :=
  { name := "linfer_cdsp_qsa_block4_flash"
    retTy := .int .i32
    params := [
      { name := "vtcm_base", ty := .ptr 0 },
      { name := "ddr_kv_cache", ty := .ptr 0 },
      { name := "cos_sin_qk_norm", ty := .ptr 0 },
      { name := "active_blocks", ty := .ptr 0 },
      { name := "tree_mask", ty := .ptr 0 }
    ]
    blocks := [{
      label := "entry"
      body := [
        .getelementptr "vtcm_q_and_gate" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.qAndGateBase)] 0,
        .getelementptr "vtcm_kv_new" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.kvNewBase)] 0,
        .getelementptr "vtcm_scratch" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.scratchBase)] 0,
        .getelementptr "vtcm_attn_out" true (.int .i8) (.reg "vtcm_base") [(.i32, i32Op cfg.attnOutBase)] 0,
        .call none .void "linfer_hvx_qsa_block4_flash" [
          (.ptr 0, .reg "vtcm_q_and_gate"),
          (.ptr 0, .reg "vtcm_kv_new"),
          (.ptr 0, .reg "ddr_kv_cache"),
          (.ptr 0, .reg "cos_sin_qk_norm"),
          (.ptr 0, .reg "active_blocks"),
          (.ptr 0, .reg "tree_mask"),
          (.ptr 0, .reg "vtcm_scratch"),
          (.ptr 0, .reg "vtcm_attn_out"),
          (.int .i32, i32Op batchTokens),
          (.int .i32, i32Op kvSeqLen),
          (.int .i32, i32Op activeBlockCount)
        ] .ccc
      ]
      term := .ret (some (.int .i32, i32Op 0))
    }] }

/-- Lower one QSA step.
    Refuses an invalid `cfg`, `batchTokens` outside `1..maxBatchTokens`, an extended cache
    `kvSeqLen + batchTokens` past `maxKvSeqLen`, zero active blocks, more active blocks than
    `maxActiveBlocks`, or a length that does not fit in a signed `i32`. Does not take `layerIdx`,
    `active_blocks`, or `tree_mask`: the host must accept `planQsaStep` before it writes those
    buffers. One function, no `alloca`, no globals. -/
def lowerQsaFlashModule (target : TargetProfile) (cfg : QsaVtcmConfig)
    (batchTokens kvSeqLen activeBlockCount : Nat) : Option LLVMModule :=
  let i32Max := 2147483647
  if !decide cfg.valid || !(1 ≤ batchTokens) || !(batchTokens ≤ cfg.maxBatchTokens) ||
      !(kvSeqLen + batchTokens ≤ cfg.maxKvSeqLen) || !(1 ≤ activeBlockCount) ||
      !(activeBlockCount ≤ cfg.maxActiveBlocks) ||
      cfg.vtcmTotalBytes > i32Max ||
      cfg.qAndGateBytes > i32Max || cfg.kvNewBytes > i32Max ||
      cfg.scratchBytes > i32Max || cfg.attnOutBytes > i32Max ||
      batchTokens > i32Max || kvSeqLen + batchTokens > i32Max || activeBlockCount > i32Max then
    none
  else
    some {
      dataLayout := target.llvmDataLayout
      triple := target.llvmTriple
      globals := []
      externs := qsaExterns
      fns := [qsaFlashFn cfg batchTokens kvSeqLen activeBlockCount]
    }

end LeanInfer.Hexagon
