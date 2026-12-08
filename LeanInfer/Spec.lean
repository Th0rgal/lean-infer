import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Planner.DirectIo
import LeanNative.Backend.LLVMAst

/-!
# `LeanInfer.Spec` — Plain Lean 4 Contracts for Static SRAM, VA-Bank, `O_DIRECT` & Freestanding Codegen

Follows `formal-specs` Summit criteria:
1. **Simplicity**: Observable contracts over plain Lean structures (`SramArenaPlan`, `VaBankPlan`,
   `DirectIoReadReq`, `LLVMModule`), zero external wrapper types.
2. **No overlap**: Logical conjunct independence, mutually exclusive `some plan` vs `none` fail-closed
   planner outcomes, and explicit disjoint memory footprints (`SlicesDisjoint`).
3. **Scoped completeness**: Explicitly relative to modeled hardware profiles (`TargetProfile`) and
   stated C/QuRT/Linux TCB in `TRUSTED.md`.
-/

namespace LeanInfer.Spec

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanNative.Backend.LLVMAst

/-- Two SRAM byte intervals `[a.offset, a.endOffset)` and `[b.offset, b.endOffset)` do not overlap. -/
def SlicesDisjoint (a b : SramSlice) : Prop :=
  a.endOffset ≤ b.offset ∨ b.endOffset ≤ a.offset

/-- An SRAM slice is non-empty, aligned to `align`, and bounded by `limit`. -/
def SliceWellFormed (s : SramSlice) (align limit : Nat) : Prop :=
  0 < align ∧
  0 < s.byteLen ∧
  s.offset % align = 0 ∧
  s.byteLen % align = 0 ∧
  s.endOffset ≤ limit

/-- Top-level SRAM / VTCM arena contract:
    1. All 5 functional regions are non-empty, `tileAlignBytes`-aligned, and fit within `target.sramBytes`.
    2. All 5 functional regions are pairwise disjoint.
    3. Every async DMA ping-pong step writes into an SRAM region strictly disjoint from the
       concurrent HMX compute read buffer, the live activation/residual stream, the pinned
       Gated DeltaNet recurrent state, and the QSA/router scratchpad. -/
def SramArenaSound (target : TargetProfile) (plan : SramArenaPlan) : Prop :=
  plan.totalBytes ≤ target.sramBytes ∧
  SliceWellFormed plan.activationResidual  target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.dmaPingA            target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.dmaPongB            target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.deltaNetState       target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.qsaScratchAndRouter target.tileAlignBytes plan.totalBytes ∧
  SlicesDisjoint plan.activationResidual plan.dmaPingA ∧
  SlicesDisjoint plan.activationResidual plan.dmaPongB ∧
  SlicesDisjoint plan.activationResidual plan.deltaNetState ∧
  SlicesDisjoint plan.activationResidual plan.qsaScratchAndRouter ∧
  SlicesDisjoint plan.dmaPingA plan.dmaPongB ∧
  SlicesDisjoint plan.dmaPingA plan.deltaNetState ∧
  SlicesDisjoint plan.dmaPingA plan.qsaScratchAndRouter ∧
  SlicesDisjoint plan.dmaPongB plan.deltaNetState ∧
  SlicesDisjoint plan.dmaPongB plan.qsaScratchAndRouter ∧
  SlicesDisjoint plan.deltaNetState plan.qsaScratchAndRouter ∧
  ∀ step ∈ plan.pingPongSteps,
    SlicesDisjoint step.dmaWriteSlice step.computeReadSlice ∧
    SlicesDisjoint step.dmaWriteSlice plan.activationResidual ∧
    SlicesDisjoint step.dmaWriteSlice plan.deltaNetState ∧
    SlicesDisjoint step.dmaWriteSlice plan.qsaScratchAndRouter

/-- Top-level 32-bit CDSP Virtual-Address Bank & `rpcmem` Budget Contract:
    1. Every bank fits within `target.vaWindowBytes` (`<= 3.5 GiB` on Hexagon CDSP).
    2. Total `pinnedRpcmem` bank bytes never exceed `target.maxPinnedRpcmemBytes`.
    3. Every tensor binding is `tileAlignBytes`-aligned and falls strictly inside its assigned bank. -/
def VaBankPlanSound (target : TargetProfile) (tensors : List WeightTensorDesc) (plan : VaBankPlan) : Prop :=
  0 < target.tileAlignBytes ∧
  plan.bindings.length = tensors.length ∧
  plan.pinnedBytes ≤ target.maxPinnedRpcmemBytes ∧
  (∀ bank ∈ plan.banks, 0 < bank.totalBytes ∧ bank.totalBytes ≤ target.vaWindowBytes) ∧
  (∀ bind ∈ plan.bindings,
    0 < bind.byteLen ∧
    bind.offset % target.tileAlignBytes = 0 ∧
    ∃ bank ∈ plan.banks,
      bank.bankId = bind.bankId ∧
      bind.offset + bind.byteLen ≤ bank.totalBytes)

/-- Top-level 4 KB UFS `O_DIRECT` Flash-Page Read Contract (Engram 20B):
    1. `pageOffset` and `byteLen` are exact multiples of `osDirectAlign` (4096 B).
    2. Zero sector straddling: each lookup reads exactly 1 container page (`byteLen = hook.pageBytes`),
       and the target n-gram slot `[slotByteOff, slotByteOff + slotByteLen)` sits completely inside it.
    3. Read stays strictly within `fileTotalBytes`. -/
def DirectIoReadSound
    (hook : EngramHookSpec)
    (fileTotalBytes osDirectAlign : Nat)
    (req : DirectIoReadReq) : Prop :=
  0 < osDirectAlign ∧
  req.rowIdx < hook.numRows ∧
  req.pageOffset % osDirectAlign = 0 ∧
  req.byteLen % osDirectAlign = 0 ∧
  req.byteLen = hook.pageBytes ∧
  req.pageOffset + req.byteLen ≤ fileTotalBytes ∧
  req.slotByteOff + req.slotByteLen ≤ req.byteLen

/-- Freestanding CDSP `LLVMModule` Contract (grounded directly in `LeanNative.Backend.LLVMAst`):
    1. Exact target triple and 32-bit data layout match `target`.
    2. Zero stack `.alloca` instructions (all scratch lives in the verified static VTCM arena).
    3. Every `.call` instruction targets either an internal `m.fns` function or an explicitly
       allowlisted leaf micro-kernel in `allowedExterns` with exact return and parameter types
       (forbidding `malloc`, `free`, and `lean_*` hosted runtime symbols). -/
def AllowedCDSPInstr (m : LLVMModule) (allowedExterns : List LLVMExtern) : LLVMInstr → Prop
  | .alloca .. => False
  | .call _ retTy callee args _ =>
    (∃ fn ∈ m.fns, fn.name = callee ∧ fn.retTy = retTy ∧ fn.params.map (·.ty) = args.map Prod.fst) ∨
    (∃ ext ∈ allowedExterns, ext.name = callee ∧ ext.retTy = retTy ∧ ext.paramTys = args.map Prod.fst)
  | _ => True

def FreestandingCDSPModuleSound
    (target : TargetProfile)
    (allowedExterns : List LLVMExtern)
    (m : LLVMModule) : Prop :=
  m.triple = target.llvmTriple ∧
  m.dataLayout = target.llvmDataLayout ∧
  (∀ ext ∈ m.externs, ext ∈ allowedExterns) ∧
  (∀ fn ∈ m.fns, ∀ blk ∈ fn.blocks, ∀ ins ∈ blk.body, AllowedCDSPInstr m allowedExterns ins)

end LeanInfer.Spec
