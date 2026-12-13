import LeanInfer.Pack.LinferFormat

/-!
# `.linfer` container directory contract

`LinferManifestSound target m` is the plain-`Prop` meaning of a well-formed `.linfer` v2 directory
for a target profile. `LeanInfer.Proofs.LinferManifestProofs` proves it equivalent to the executable
validator `LeanInfer.Pack.checkLinferManifestBool`, which `decodeAndValidateLinferDirectory?` runs on
every container before any payload is read.
-/

namespace LeanInfer.Contracts

open LeanInfer.IR LeanInfer.Targets LeanInfer.Planner LeanInfer.Pack

/-- A tensor name is 1 to 64 UTF-8 bytes with no NUL byte (it is stored NUL-padded in a 64 B field). -/
def ValidTensorName (s : String) : Prop :=
  0 < s.toUTF8.size ∧ s.toUTF8.size ≤ linferMaxNameBytes ∧
    ∀ i, i < s.toUTF8.size → s.toUTF8.get! i ≠ 0

/-- Two VA banks occupy disjoint host-file byte ranges. -/
def BanksDisjoint (b1 b2 : VaBank) : Prop :=
  b1.hostFileOffset + b1.totalBytes ≤ b2.hostFileOffset ∨
    b2.hostFileOffset + b2.totalBytes ≤ b1.hostFileOffset

/-- Two tensors in the same bank occupy disjoint in-bank byte ranges. -/
def TensorsDisjoint (t1 t2 : LinferTensorEntry) : Prop :=
  t1.bankId = t2.bankId →
    t1.inBankOffset + t1.byteLen ≤ t2.inBankOffset ∨ t2.inBankOffset + t2.byteLen ≤ t1.inBankOffset

/-- A bank lies after the directory, is whole direct-I/O pages, fits one VA window, and is
    addressable with the target's pointer width. -/
def ValidBank (target : TargetProfile) (dataOffset : Nat) (b : VaBank) : Prop :=
  dataOffset ≤ b.hostFileOffset ∧
  0 < b.totalBytes ∧
  b.firstLayer ≤ b.lastLayer ∧
  b.hostFileOffset % target.directIoPageBytes = 0 ∧
  b.totalBytes % target.directIoPageBytes = 0 ∧
  b.totalBytes ≤ target.vaWindowBytes ∧
  (target.pointerBits ≤ 32 → b.totalBytes ≤ 2147483647)

/-- A tensor has a valid name, a non-empty shape, exactly the tiled byte length of its format, a
    power-of-two Hadamard block of at least 64 dividing `cols` when rotated (`hq2Had`/`hq3Had`
    mandatory; `hq4Tile` optional, allowing `0` or rotated `≥ 64`; `0` for all other formats),
    a tile-aligned offset, and lies inside an existing bank. -/
def ValidTensor (target : TargetProfile) (banks : List VaBank) (t : LinferTensorEntry) : Prop :=
  ValidTensorName t.name ∧
  0 < t.rows ∧
  0 < t.cols ∧
  t.byteLen = t.fmt.tiledBytes t.rows t.cols ∧
  0 < t.byteLen ∧
  (if isHadamardRotatedQuant t.fmt then
     t.hadBlock.isPowerOfTwo ∧ 64 ≤ t.hadBlock ∧ t.cols % t.hadBlock = 0
   else if allowsOptionalHadamardQuant t.fmt then
     t.hadBlock = 0 ∨ (t.hadBlock.isPowerOfTwo ∧ 64 ≤ t.hadBlock ∧ t.cols % t.hadBlock = 0)
   else t.hadBlock = 0) ∧
  t.inBankOffset % target.tileAlignBytes = 0 ∧
  ∃ b ∈ banks, b.bankId = t.bankId ∧ t.inBankOffset + t.byteLen ≤ b.totalBytes

/-- A `.linfer` v2 directory is sound for `target`. -/
def LinferManifestSound (target : TargetProfile) (m : LinferManifest) : Prop :=
  0 < target.tileAlignBytes ∧
  0 < target.directIoPageBytes ∧
  m.directoryEndOffset ≤ m.dataOffset ∧
  m.dataOffset % target.directIoPageBytes = 0 ∧
  (m.banks.map (·.bankId)).Nodup ∧
  (m.tensors.map (·.name)).Nodup ∧
  m.banks.Pairwise BanksDisjoint ∧
  sumPinnedBankBytes m.banks ≤ target.maxPinnedRpcmemBytes ∧
  (∀ b ∈ m.banks, ValidBank target m.dataOffset b) ∧
  m.tensors.Pairwise TensorsDisjoint ∧
  (∀ t ∈ m.tensors, ValidTensor target m.banks t)

/-- A validator `check` decides `LinferManifestSound` exactly (parameterised so a weakened or
    strengthened validator is refutable against the same statement). -/
def LinferValidatorExact (check : TargetProfile → LinferManifest → Bool) : Prop :=
  ∀ target m, check target m = true ↔ LinferManifestSound target m

end LeanInfer.Contracts
