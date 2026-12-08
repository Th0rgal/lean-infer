import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Spec
import LeanInfer.Hexagon.ABI
import LeanNative.Backend.LLVMAst

namespace LeanInfer.Hexagon

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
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

end LeanInfer.Hexagon
