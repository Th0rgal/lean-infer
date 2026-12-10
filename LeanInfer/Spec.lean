import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Planner.VaBanks
import LeanInfer.Planner.DirectIo
import LeanInfer.Pack.SwizzleMath
import LeanNative.Backend.LLVMAst

/-!
# `LeanInfer.Spec` — Hardened Plain Lean 4 Contracts (Wave 1 Freeze)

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
open LeanInfer.Pack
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
    5. `pingPongSteps` covers exact ordered step indices `0 .. numActiveExperts - 1`, and every step `s`:
       - uses exact complementary `(dmaPingA, dmaPongB)` slices determined by `stepIdx % 2`,
       - waits on `waitDmaChannel = stepIdx % 2` before HMX reads `computeReadSlice`,
       - prefetches `some (stepIdx + 1)` on channel `some ((stepIdx + 1) % 2)` iff `stepIdx + 1 < numActiveExperts`,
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
  plan.pingPongSteps.map (·.stepIdx) = List.range plan.numActiveExperts ∧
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
    step.prefetchChannel? = (if step.stepIdx + 1 < plan.numActiveExperts then some ((step.stepIdx + 1) % 2) else none) ∧
    SlicesSeparatedBy step.dmaWriteSlice step.computeReadSlice    plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.activationResidual  plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.deltaNetState       plan.guardBytes ∧
    SlicesSeparatedBy step.dmaWriteSlice plan.qsaScratchAndRouter plan.guardBytes

/-- Two VA banks occupy non-overlapping byte intervals `[hostFileOffset, hostFileOffset + totalBytes)`
    in the packed `.linfer` host file. -/
def BanksDisjointInFile (b1 b2 : VaBank) : Prop :=
  b1.hostFileOffset + b1.totalBytes ≤ b2.hostFileOffset ∨
  b2.hostFileOffset + b2.totalBytes ≤ b1.hostFileOffset

/-- Two tensor bindings inside the same VA bank do not overlap in `[offset, offset + byteLen)`. -/
def BindingsDisjointInBank (b1 b2 : TensorBankBinding) : Prop :=
  b1.bankId = b2.bankId →
    b1.offset + b1.byteLen ≤ b2.offset ∨ b2.offset + b2.byteLen ≤ b1.offset

/-- Top-level Virtual-Address Bank & `rpcmem` Budget Contract:
    1. Exact 1-to-1 `(name, layerIdx, byteLen)` correspondence between `tensors` and `plan.bindings`.
    2. Unique `bankId`s across `plan.banks` and pairwise non-overlapping 4096B-aligned `hostFileOffset` ranges.
    3. Exact byte-conservation laws: `plan.pinnedBytes = sumPinnedBankBytes plan.banks`
       (`<= target.maxPinnedRpcmemBytes`) and `plan.totalBytes = sumAllBankBytes plan.banks`.
    4. Every bank is non-empty, `directIoPageBytes` (4096 B) aligned in both `totalBytes` and `hostFileOffset`,
       `<= target.vaWindowBytes`, and on 32-bit targets strictly `< 2^31` (`<= 2147483647`).
    5. Every binding is `tileAlignBytes`-aligned, fits inside its bank, and all distinct bindings
       in `plan.bindings` sharing a `bankId` are pairwise non-overlapping (`List.Pairwise`). -/
def VaBankPlanSound (target : TargetProfile) (tensors : List WeightTensorDesc) (plan : VaBankPlan) : Prop :=
  0 < target.tileAlignBytes ∧
  0 < target.directIoPageBytes ∧
  plan.bindings.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) =
    tensors.map (fun d => (d.name, d.layerIdx, d.byteLen)) ∧
  (plan.banks.map (·.bankId)).Nodup ∧
  List.Pairwise BanksDisjointInFile plan.banks ∧
  plan.pinnedBytes = sumPinnedBankBytes plan.banks ∧
  plan.totalBytes  = sumAllBankBytes plan.banks ∧
  plan.pinnedBytes ≤ target.maxPinnedRpcmemBytes ∧
  (∀ bank ∈ plan.banks,
    0 < bank.totalBytes ∧
    bank.hostFileOffset % target.directIoPageBytes = 0 ∧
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
    3. Enforces intra-page `slotAlignBytes` alignment, strict payload-vs-metadata separation
       (`slotByteOff + slotByteLen <= rowsPerPage * rowPackedBytes` with `scaleBytesPerRow` and `headerBytes`
       reserved inside `pageBytes`), zero 4 KB page straddling (`byteLen = 4096`), and full-table `fileTotalBytes` adequacy. -/
def DirectIoReadSound
    (hook : EngramHookSpec)
    (fileTotalBytes : Nat)
    (req : DirectIoReadReq) : Prop :=
  hook.pageBytes = ufsDirectPageAlign ∧
  0 < hook.rowsPerPage ∧
  0 < hook.rowPackedBytes ∧
  0 < hook.slotAlignBytes ∧
  hook.rowsPerPage * (hook.rowPackedBytes + hook.scaleBytesPerRow) + hook.headerBytes ≤ hook.pageBytes ∧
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
  req.slotByteOff + req.slotByteLen ≤ hook.rowsPerPage * hook.rowPackedBytes ∧
  req.slotByteOff + req.slotByteLen ≤ req.byteLen ∧
  ((hook.numRows + hook.rowsPerPage - 1) / hook.rowsPerPage) * hook.pageBytes ≤ fileTotalBytes ∧
  req.pageOffset + req.byteLen ≤ fileTotalBytes

/-- Freestanding CDSP `LLVMModule` Contract (grounded directly in `LeanNative.Backend.LLVMAst`):
    1. Exact target triple and 32-bit data layout match `target`.
    2. Zero mutable globals and duplicate-free extern declarations `m.externs ⊆ allowedExterns`.
    3. Zero stack `.alloca` instructions; every `.call` matches an internal `m.fns` symbol or a
       declared extern in `m.externs` (hence in `allowedExterns`) with exact return and parameter types. -/
def AllowedCDSPInstr (m : LLVMModule) : LLVMInstr → Prop
  | .alloca .. => False
  | .call _ retTy callee args _ =>
    (∃ fn ∈ m.fns, fn.name = callee ∧ fn.retTy = retTy ∧ fn.params.map (·.ty) = args.map Prod.fst) ∨
    (∃ ext ∈ m.externs, ext.name = callee ∧ ext.retTy = retTy ∧ ext.paramTys = args.map Prod.fst)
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
  (∀ fn ∈ m.fns, ∀ blk ∈ fn.blocks, ∀ ins ∈ blk.body, AllowedCDSPInstr m ins)

/-! ## Wave 2 — Clean-Slate `.linfer` Tile-Swizzle & Walsh-Hadamard Contracts -/

/-- Top-level HMX Super-Tile Swizzle Contract:
    for every row `r` of a `64 x 64` 4-tile super-tile, the HMX `2 x 2` crouton schedule
    (`4 x 32x32` sub-tiles accumulated in depth-4 K-chunks, inline FP16 row scales) computes
    exactly the row-major scaled integer dot product. -/
def TileSwizzleEquiv
    (level : Fin 64 → Fin 64 → Int)
    (scale : Fin 64 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Prop :=
  hmxFourSubtileRowDot level scale x r = superTileRowDot level scale x r

/-- Top-level Walsh-Hadamard Rotation Contract (part 1):
    the unnormalized integer Fast Walsh-Hadamard Transform is an involution up to `2^k`. -/
def FwhtInvolution (k : Nat) (v : HVec k) : Prop :=
  HVec.fwht (HVec.fwht v) = HVec.scale (pow2 k) v

/-- Top-level Walsh-Hadamard Rotation Contract (part 2):
    rotating both operands preserves the inner product up to the `2^k` scale factor, so the
    `HQ2_HAD` / `HQ3_HAD` rotated-domain dot product equals the original-domain dot product
    after the single `1 / 2^k` normalization applied at pack time and at activation time. -/
def FwhtInnerProductInvariant (k : Nat) (w x : HVec k) : Prop :=
  HVec.dot (HVec.fwht w) (HVec.fwht x) = pow2 k * HVec.dot w x

end LeanInfer.Spec
