import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Spec
import LeanInfer.Hexagon.ABI
import LeanNative.Backend.LLVMAst

namespace LeanInfer.Hexagon

open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

/-- Decidable check corresponding 1-to-1 to `AllowedCDSPInstr m allowedExterns ins`. -/
def isAllowedCDSPInstr (m : LLVMModule) (allowedExterns : List LLVMExtern) : LLVMInstr → Bool
  | .alloca .. => false
  | .call _ retTy callee args _ =>
    let argTys := args.map Prod.fst
    let internalOk := m.fns.any fun fn =>
      fn.name == callee && fn.retTy == retTy && fn.params.map (·.ty) == argTys
    let externOk := allowedExterns.any fun ext =>
      ext.name == callee && ext.retTy == retTy && ext.paramTys == argTys
    internalOk || externOk
  | _ => true

/-- Executable freestanding admission gate for Hexagon CDSP (`v79`/`v81`) `LLVMModule`s.
    Forbids `.alloca`, hosted heap allocators, and non-allowlisted external symbols. -/
def isFreestandingHexagonModule
    (target : TargetProfile := TargetProfile.sm8750HexagonV79)
    (allowedExterns : List LLVMExtern := cdspLeafExterns)
    (m : LLVMModule) : Bool :=
  (m.triple == target.llvmTriple) &&
  (m.dataLayout == target.llvmDataLayout) &&
  m.externs.all (fun ext => allowedExterns.contains ext) &&
  m.fns.all fun fn =>
    fn.blocks.all fun blk =>
      blk.body.all (isAllowedCDSPInstr m allowedExterns)

/-- Emit a verified freestanding Hexagon CDSP layer-step `LLVMModule` over static VTCM offsets
    from `SramArenaPlan` (zero stack `.alloca`, zero heap allocation, lossless `LLVMAst.PP.ppModule`). -/
def lowerFusedLayerModule
    (target : TargetProfile)
    (arena : SramArenaPlan)
    (hiddenDim microBatchTokens : Nat) : LLVMModule :=
  let i32Const (n : Nat) : Operand := .constInt .i32 (BitVec.ofNat 32 n)
  let ptrBase (reg : String) (off : Nat) (dst : String) : LLVMInstr :=
    .getelementptr dst true (.int .i8) (.reg reg) [(.i32, i32Const off)] 0
  let entryInstrs : List LLVMInstr := [
    ptrBase "vtcm_base" arena.activationResidual.offset  "act_ptr",
    ptrBase "vtcm_base" arena.dmaPingA.offset            "ping_a_ptr",
    ptrBase "vtcm_base" arena.dmaPongB.offset            "pong_b_ptr",
    ptrBase "vtcm_base" arena.deltaNetState.offset       "state_ptr",
    ptrBase "vtcm_base" arena.qsaScratchAndRouter.offset "scratch_ptr",
    -- Step 1: Fused HVX RMSNorm + 11-stage Walsh-Hadamard transform inside VTCM
    .call none .void "linfer_hvx_rmsnorm_fwht" [
      (.ptr 0, .reg "act_ptr"),
      (.ptr 0, .reg "norm_weight_ptr"),
      (.ptr 0, .reg "scratch_ptr"),
      (.i32 |> .int, i32Const microBatchTokens),
      (.i32 |> .int, i32Const hiddenDim),
      (.i32 |> .int, i32Const 1)
    ] .ccc,
    -- Step 2: Prefetch expert slot 0 into VTCM `ping_a_ptr`
    .call none .void "linfer_vtcm_dma_pingpong" [
      (.ptr 0, .reg "ping_a_ptr"),
      (.ptr 0, .reg "bank_base"),
      (.i32 |> .int, i32Const arena.dmaPingA.byteLen),
      (.i32 |> .int, i32Const 0)
    ] .ccc,
    -- Step 3: HMX quantized tile GEMM from VTCM `ping_a_ptr`
    .call none .void "linfer_hmx_gemm_qtile" [
      (.ptr 0, .reg "act_ptr"),
      (.ptr 0, .reg "ping_a_ptr"),
      (.ptr 0, .reg "scratch_ptr"),
      (.i32 |> .int, i32Const microBatchTokens),
      (.i32 |> .int, i32Const hiddenDim),
      (.i32 |> .int, i32Const hiddenDim),
      (.i32 |> .int, i32Const 2)
    ] .ccc
  ]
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
      body  := entryInstrs
      term  := .ret (some (.int .i32, i32Const 0))
    }]
  }
  { dataLayout := target.llvmDataLayout
    triple     := target.llvmTriple
    globals    := []
    externs    := [
      cdspLeafExterns[0]!,
      cdspLeafExterns[1]!,
      cdspLeafExterns[5]!
    ]
    fns        := [fn] }

end LeanInfer.Hexagon
