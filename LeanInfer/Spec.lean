import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Planner.DirectIo
import LeanNative.Backend.LLVMAst

/-!
# `LeanInfer.Spec` — Hardened Plain Lean 4 Contracts (Post-Early-Quorum Freeze)

Follows `formal-specs` Summit criteria:
1. **Simplicity**: Observable contracts over plain Lean structures (`SramArenaPlan`, `VaBankPlan`,
   `DirectIoReadReq`, `LLVMModule`), zero external wrapper types.
2. **No overlap**: Logical clause independence, mutually exclusive `some plan` vs `none` fail-closed
   outcomes, and explicit guard-band-separated disjoint footprints (`SlicesSeparatedBy`).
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

/-- Stronger separation with at least `guardBytes` unallocated HVX guard space between `a` and `b`. -/
def SlicesSeparatedBy (a b : SramSlice) (guardBytes : Nat) : Prop :=
  a.endOffset + guardBytes ≤ b.offset ∨ b.endOffset + guardBytes ≤ a.offset

/-- An SRAM slice is non-empty, `align`-aligned, and fits inside `[0, limit)`. -/
def SliceWellFormed (s : SramSlice) (align limit : Nat) : Prop :=
  0 < align ∧
  0 < s.byteLen ∧
  s.offset % align = 0 ∧
  s.byteLen % align = 0 ∧
  s.endOffset ≤ limit

/-- Top-level SRAM / VTCM Arena & Async DMA Ping-Pong Contract:
    1. Fits inside `target.sramBytes` AND signed 32-bit `i32` GEP limit (`<= 2^31 - 1`).
    2. `guardBytes >= target.sramGuardBytes` and `guardBytes >= target.tileAlignBytes`.
    3. All 5 functional regions are `tileAlignBytes`-aligned, non-empty, and pairwise separated
       by at least `guardBytes` (preventing 128-byte HVX tail reads from touching active DMA buffers).
    4. Prologue loads slot `0` into `dmaPingA` on DMA channel `0`.
    5. `pingPongSteps` has exact length `numActiveExperts > 0`, and every step `s`:
       - uses exact complementary `(dmaPingA, dmaPongB)` slices determined by `stepIdx % 2`,
       - waits on `waitDmaChannel = stepIdx % 2` before HMX reads `computeReadSlice`,
       - prefetches `some (stepIdx + 1)` iff `stepIdx + 1 < numActiveExperts` (never OOB),
       - writes DMA strictly disjoint (with `guardBytes` margin) from concurrent HMX compute,
         live activation/residual stream, pinned Gated DeltaNet state, and QSA/router scratch. -/
def SramArenaSound (target : TargetProfile) (plan : SramArenaPlan) : Prop :=
  plan.totalBytes ≤ target.sramBytes ∧
  plan.totalBytes ≤ 2147483647 ∧
  0 < plan.numActiveExperts ∧
  target.tileAlignBytes ≤ plan.guardBytes ∧
  target.sramGuardBytes ≤ plan.guardBytes ∧
  plan.prologueLoadSlice = plan.dmaPingA ∧
  plan.prologueChannel = 0 ∧
  plan.pingPongSteps.length = plan.numActiveExperts ∧
  SliceWellFormed plan.activationResidual  target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.dmaPingA            target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.dmaPongB            target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.deltaNetState       target.tileAlignBytes plan.totalBytes ∧
  SliceWellFormed plan.qsaScratchAndRouter target.tileAlignBytes plan.totalBytes ∧
  SlicesSeparatedBy plan.activationResidual plan.dmaPingA            plan.guardBytes ∧
  SlicesSeparatedBy plan.activationResidual plan.dmaPongB            plan.guardBytes ∧
  SlicesSeparatedBy plan.activationResidual plan.deltaNetState       plan.guardBytes ∧
  SlicesSeparatedBy plan.activationResidual plan.qsaScratchAndRouter plan.guardBytes ∧
  SlicesSeparatedBy plan.dmaPingA           plan.dmaPongB            plan.guardBytes ∧
  SlicesSeparatedBy plan.dmaPingA           plan.deltaNetState       plan.guardBytes ∧
  SlicesSeparatedBy plan.dmaPingA           plan.qsaScratchAndRouter plan.guardBytes ∧
  SlicesSeparatedBy plan.dmaPongB           plan.deltaNetState       plan.guardBytes ∧
  SlicesSeparatedBy plan.dmaPongB           plan.qsaScratchAndRouter plan.guardBytes ∧
  SlicesSeparatedBy plan.deltaNetState      plan.qsaScratchAndRouter plan.guardBytes ∧
  ∀ step ∈ plan.pingPongSteps,
    step.stepIdx < plan.numActiveExperts ∧
    step.activeExpertSlot = step.stepIdx ∧
    step.waitDmaChannel = step.stepIdx % 2 ∧
    step.computeReadSlice = (if step.stepIdx % 2 == 0 then plan.dmaPingA else plan.dmaPongB) ∧
    step.dmaWriteSlice    = (if step.stepIdx % 2 == 0 then plan.dmaPongB else plan.dmaPingA) ∧
    step.prefetchSlot?    = (if step.stepIdx + 1 < plan.numActiveExperts then some (step.stepIdx + 1) else none) ∧
    SlicesSeparatedBy step.dmaWriteSlice step.computeReadSlice    plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.activationResidual  plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.deltaNetState       plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.qsaScratchAndRouter plan.guardBytes

/-- 1-to-1 correspondence between an input `WeightTensorDesc` and an output `TensorBankBinding`. -/
def BindingMatchesDesc (d : WeightTensorDesc) (b : TensorBankBinding) : Prop :=
  b.tensorName = d.name ∧ b.layerIdx = d.layerIdx ∧ b.byteLen = d.byteLen

/-- Two tensor bindings inside the same VA bank do not overlap in `[offset, offset + byteLen)`. -/
def BindingsDisjointInBank (b1 b2 : TensorBankBinding) : Prop :=
  b1.bankId = b2.bankId →
    b1.offset + b1.byteLen ≤ b2.offset ∨ b2.offset + b2.byteLen ≤ b1.offset

/-- Top-level Virtual-Address Bank & `rpcmem` Budget Contract:
    1. Exact 1-to-1 `List.Forall₂ BindingMatchesDesc tensors plan.bindings` correspondence.
    2. Unique `bankId`s across `plan.banks`.
    3. Exact byte-conservation laws: `plan.pinnedBytes = sumPinnedBankBytes plan.banks`
       (`<= target.maxPinnedRpcmemBytes`) and `plan.totalBytes = sumAllBankBytes plan.banks`.
    4. Every bank is non-empty, `directIoPageBytes` (4096 B) aligned, `<= target.vaWindowBytes`,
       and on 32-bit targets strictly `< 2^31` (`<= 2147483647`, eliminating signed `i32` wraparound).
    5. Every binding is `tileAlignBytes`-aligned, fits inside its bank, and all distinct bindings
       in `plan.bindings` sharing a `bankId` are pairwise non-overlapping (`List.Pairwise`). -/
def VaBankPlanSound (target : TargetProfile) (tensors : List WeightTensorDesc) (plan : VaBankPlan) : Prop :=
  0 < target.tileAlignBytes ∧
  0 < target.directIoPageBytes ∧
  plan.bindings.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) =
    tensors.map (fun d => (d.name, d.layerIdx, d.byteLen)) ∧
  (plan.banks.map (·.bankId)).Nodup ∧
  plan.pinnedBytes = sumPinnedBankBytes plan.banks ∧
  plan.totalBytes  = sumAllBankBytes plan.banks ∧
  plan.pinnedBytes ≤ target.maxPinnedRpcmemBytes ∧
  (∀ bank ∈ plan.banks,
    0 < bank.totalBytes ∧
    bank.totalBytes % target.directIoPageBytes = 0 ∧
    bank.totalBytes ≤ target.vaWindowBytes ∧
    (target.pointerBits ≤ 32 → bank.totalBytes ≤ 2147483647)) ∧
  List.Pairwise BindingsDisjointInBank plan.bindings ∧
  (∀ bind ∈ plan.bindings,
    0 < bind.byteLen ∧
    bind.offset % target.tileAlignBytes = 0 ∧
    ∃ bank ∈ plan.banks,
      bank.bankId = bind.bankId ∧
      bind.offset + bind.byteLen ≤ bank.totalBytes)

/-- Top-level 4 KB UFS `O_DIRECT` Flash-Page Read Contract (Engram 20B):
    1. Enforces all three Linux `O_DIRECT` 4096-byte alignment legs: `bufferAlign`, `pageOffset`, `byteLen`.
    2. Ties `pageOffset`, `inPageSlot`, `slotByteOff`, and `slotByteLen` by exact arithmetic to `rowIdx`
       and `hook` (ruling out wrong-row / wrong-slot mutants).
    3. Enforces intra-page `slotAlignBytes` alignment, zero 4 KB page straddling (`byteLen = 4096`),
       and full-table `fileTotalBytes` adequacy. -/
def DirectIoReadSound
    (hook : EngramHookSpec)
    (fileTotalBytes : Nat)
    (req : DirectIoReadReq) : Prop :=
  hook.pageBytes = ufsDirectPageAlign ∧
  0 < hook.rowsPerPage ∧
  0 < hook.rowPackedBytes ∧
  0 < hook.slotAlignBytes ∧
  req.headIdx < hook.numHashHeads ∧
  req.rowIdx < hook.numRows ∧
  0 < req.bufferAlign ∧
  req.bufferAlign % ufsDirectPageAlign = 0 ∧
  req.pageOffset % ufsDirectPageAlign = 0 ∧
  req.byteLen = ufsDirectPageAlign ∧
  req.pageOffset = (req.rowIdx / hook.rowsPerPage) * hook.pageBytes ∧
  req.inPageSlot = req.rowIdx % hook.rowsPerPage ∧
  req.slotByteOff = req.inPageSlot * hook.rowPackedBytes ∧
  req.slotByteLen = hook.rowPackedBytes ∧
  req.slotByteOff % hook.slotAlignBytes = 0 ∧
  req.slotByteOff + req.slotByteLen ≤ req.byteLen ∧
  ((hook.numRows + hook.rowsPerPage - 1) / hook.rowsPerPage) * hook.pageBytes ≤ fileTotalBytes ∧
  req.pageOffset + req.byteLen ≤ fileTotalBytes

/-- Freestanding CDSP `LLVMModule` Contract (grounded directly in `LeanNative.Backend.LLVMAst`):
    1. Exact target triple and 32-bit data layout match `target`.
    2. Zero mutable globals and duplicate-free extern declarations drawn strictly from `allowedExterns`.
    3. Zero stack `.alloca` instructions; every `.call` matches an internal `m.fns` symbol or an
       allowlisted CDSP leaf micro-kernel in `allowedExterns` with exact return and parameter types. -/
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
  m.globals = [] ∧
  (m.externs.map (·.name)).Nodup ∧
  (∀ ext ∈ m.externs, ext ∈ allowedExterns) ∧
  (∀ fn ∈ m.fns, ∀ blk ∈ fn.blocks, ∀ ins ∈ blk.body, AllowedCDSPInstr m allowedExterns ins)

end LeanInfer.Spec
