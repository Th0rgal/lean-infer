import LeanInfer.Contracts.LinferManifest

/-!
# `checkLinferManifestBool` decides `LinferManifestSound`

Kernel-checked (`0 sorryAx`, no native evaluation). `linferValidatorExact_holds` proves the
executable validator equals the `Prop` contract, and two mutant validators (one dropping the
tensor-overlap check, one rejecting every manifest) are refuted against the same statement.
-/

namespace LeanInfer.Proofs

open LeanInfer.IR LeanInfer.Targets LeanInfer.Planner LeanInfer.Pack LeanInfer.Contracts

theorem nodupNatBool_iff (l : List Nat) : nodupNatBool l = true ↔ l.Nodup := by
  induction l with
  | nil => simp [nodupNatBool]
  | cons x xs ih => simp [nodupNatBool, ih, List.nodup_cons]

theorem nodupStringBool_iff (l : List String) : nodupStringBool l = true ↔ l.Nodup := by
  induction l with
  | nil => simp [nodupStringBool]
  | cons x xs ih => simp [nodupStringBool, ih, List.nodup_cons]

theorem pairwiseBool_iff {α : Type} (r : α → α → Bool) (l : List α) :
    pairwiseBool r l = true ↔ l.Pairwise (fun a b => r a b = true) := by
  induction l with
  | nil => simp [pairwiseBool]
  | cons x xs ih => simp [pairwiseBool, ih, List.pairwise_cons]

theorem banksDisjointBool_iff (b1 b2 : VaBank) :
    banksDisjointBool b1 b2 = true ↔ BanksDisjoint b1 b2 := by
  simp [banksDisjointBool, BanksDisjoint]

theorem tensorEntriesDisjointBool_iff (t1 t2 : LinferTensorEntry) :
    tensorEntriesDisjointBool t1 t2 = true ↔ TensorsDisjoint t1 t2 := by
  unfold tensorEntriesDisjointBool TensorsDisjoint
  by_cases h : t1.bankId = t2.bankId <;> simp [h]

theorem validTensorNameBool_iff (s : String) :
    validTensorNameBool s = true ↔ ValidTensorName s := by
  simp [validTensorNameBool, ValidTensorName, List.mem_range, and_assoc]

theorem isPowerOfTwo_bool_iff (n : Nat) :
    ModelArchSpec.isPowerOfTwo n = true ↔ n.isPowerOfTwo := by
  rw [← Nat.ne_zero_and_sub_one_eq_zero_iff_isPowerOfTwo]
  simp [ModelArchSpec.isPowerOfTwo]
  omega

theorem validBankForTargetBool_iff (target : TargetProfile) (d : Nat) (b : VaBank) :
    validBankForTargetBool target d b = true ↔ ValidBank target d b := by
  unfold validBankForTargetBool ValidBank
  by_cases h : target.pointerBits ≤ 32 <;> simp [h, and_assoc]

theorem validTensorEntryForTargetBool_iff (target : TargetProfile) (banks : List VaBank)
    (t : LinferTensorEntry) :
    validTensorEntryForTargetBool target banks t = true ↔ ValidTensor target banks t := by
  unfold validTensorEntryForTargetBool ValidTensor
  by_cases h : isHadamardRotatedQuant t.fmt = true <;>
    by_cases h2 : allowsOptionalHadamardQuant t.fmt = true <;>
      simp [h, h2, validTensorNameBool_iff, isPowerOfTwo_bool_iff, Bool.or_eq_true, and_assoc]

/-- Semantic-preservation theorem for the optional-Hadamard `HQ4` relaxation (`formal-specs` `S → S'`):
    on every non-`HQ4` tensor and every unrotated (`hadBlock = 0`) tensor, `ValidTensor` is
    logically equivalent to the strict mandatory-only rotation contract. -/
theorem validTensor_preserves_legacy (target : TargetProfile) (banks : List VaBank)
    (t : LinferTensorEntry) (hLeg : t.fmt ≠ .hq4Tile ∨ t.hadBlock = 0) :
    ValidTensor target banks t ↔
      (ValidTensorName t.name ∧ 0 < t.rows ∧ 0 < t.cols ∧
       t.byteLen = t.fmt.tiledBytes t.rows t.cols ∧ 0 < t.byteLen ∧
       (if isHadamardRotatedQuant t.fmt then
          t.hadBlock.isPowerOfTwo ∧ 64 ≤ t.hadBlock ∧ t.cols % t.hadBlock = 0
        else t.hadBlock = 0) ∧
       t.inBankOffset % target.tileAlignBytes = 0 ∧
       ∃ b ∈ banks, b.bankId = t.bankId ∧ t.inBankOffset + t.byteLen ≤ b.totalBytes) := by
  unfold ValidTensor
  rcases hLeg with hNe | hZero
  · cases hFmt : t.fmt <;> simp_all [isHadamardRotatedQuant, allowsOptionalHadamardQuant]
  · cases hFmt : t.fmt <;> simp_all [isHadamardRotatedQuant, allowsOptionalHadamardQuant]

/-- The executable `.linfer` validator decides `LinferManifestSound` exactly. -/
theorem linferValidatorExact_holds : LinferValidatorExact checkLinferManifestBool := by
  intro target m
  unfold checkLinferManifestBool LinferManifestSound
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, nodupNatBool_iff,
    nodupStringBool_iff, pairwiseBool_iff, banksDisjointBool_iff, tensorEntriesDisjointBool_iff,
    List.all_eq_true, validBankForTargetBool_iff, validTensorEntryForTargetBool_iff, and_assoc]

/-- Mutant validator that forgets the in-bank tensor overlap check. -/
def noOverlapCheckMutant (target : TargetProfile) (m : LinferManifest) : Bool :=
  decide (0 < target.tileAlignBytes) &&
  decide (0 < target.directIoPageBytes) &&
  decide (m.directoryEndOffset ≤ m.dataOffset) &&
  decide (m.dataOffset % target.directIoPageBytes == 0) &&
  nodupNatBool (m.banks.map (·.bankId)) &&
  nodupStringBool (m.tensors.map (·.name)) &&
  pairwiseBool banksDisjointBool m.banks &&
  decide (sumPinnedBankBytes m.banks ≤ target.maxPinnedRpcmemBytes) &&
  m.banks.all (validBankForTargetBool target m.dataOffset) &&
  m.tensors.all (validTensorEntryForTargetBool target m.banks)

/-- Mutant validator that rejects everything (too strong). -/
def rejectAllMutant (_ : TargetProfile) (_ : LinferManifest) : Bool := false

/-- Witness target: 4 KiB pages, 128 B tiles, 64-bit pointers. -/
def witnessTarget : TargetProfile :=
  { arch := .hexagonV79, name := "witness", pointerBits := 64, sramBytes := 0,
    tileAlignBytes := 128, sramGuardBytes := 0, vaWindowBytes := 8192,
    maxPinnedRpcmemBytes := 8192, directIoPageBytes := 4096, llvmTriple := "", llvmDataLayout := "" }

def witnessBank : VaBank :=
  { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 4096, totalBytes := 4096,
    residency := .pinnedRpcmem }

def witnessTensor (name : String) : LinferTensorEntry :=
  { name := name, layerIdx := 0, fmt := .f32, hadBlock := 0, rows := 1, cols := 1, bankId := 0,
    inBankOffset := 0, byteLen := QuantFormat.f32.tiledBytes 1 1, payloadCrc32 := 0 }

/-- Two distinct tensors at the same offset of the same bank: overlapping. -/
def overlapManifest : LinferManifest :=
  { dataOffset := 4096, banks := [witnessBank], tensors := [witnessTensor "a", witnessTensor "b"] }

/-- One tensor in one bank: sound. -/
def soundManifest : LinferManifest :=
  { dataOffset := 4096, banks := [witnessBank], tensors := [witnessTensor "a"] }

theorem noOverlapCheckMutant_not_exact : ¬ LinferValidatorExact noOverlapCheckMutant := by
  intro h
  have hm : noOverlapCheckMutant witnessTarget overlapManifest = true := by decide
  have hs := (h witnessTarget overlapManifest).1 hm
  have hc := (linferValidatorExact_holds witnessTarget overlapManifest).2 hs
  revert hc
  decide

theorem rejectAllMutant_not_exact : ¬ LinferValidatorExact rejectAllMutant := by
  intro h
  have hs := (linferValidatorExact_holds witnessTarget soundManifest).1 (by decide)
  exact absurd ((h witnessTarget soundManifest).2 hs) (by decide)

end LeanInfer.Proofs
