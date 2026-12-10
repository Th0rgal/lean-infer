import LeanInfer.Contracts.Wave2
import LeanInfer.Proofs.SwizzleProofs

namespace LeanInfer.Proofs

open LeanInfer.Pack LeanInfer.Contracts

/-!
# `LeanInfer.Proofs.Wave2Proofs` — Wave 2 contract extensions and mutant refutations

Discharges every contract in `LeanInfer.Contracts.Wave2` and refutes one mutant implementation per
parameterised contract (column-major storage, swapped nibbles, dropped bit plane, non-symmetric
butterfly).
-/

/-! ## 1. Storage map -/

theorem storageIdx_roundTrip : StorageMapRoundTrip storageIdx := by
  refine ⟨fun r c => ⟨?_, ?_⟩, fun i => ?_⟩
  · apply Fin.ext
    show (64 * r.val + c.val) / 64 = r.val
    omega
  · apply Fin.ext
    show (64 * r.val + c.val) % 64 = c.val
    omega
  · apply Fin.ext
    show 64 * (i.val / 64) + i.val % 64 = i.val
    omega

theorem tileStorageSwizzleEquiv_holds
    (packed : Fin 4096 → Int) (scale : Fin 64 → Int) (x : Fin 64 → Int) (r : Fin 64) :
    TileStorageSwizzleEquiv packed scale x r :=
  hmxFourSubtileRowDot_eq_superTileRowDot (fun row col => packed (storageIdx row col)) scale x r

/-! ## 2. Multi-super-tile GEMV -/

theorem multiSuperTileGemvEquiv_holds
    (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64) :
    MultiSuperTileGemvEquiv colTiles level scale x rb r :=
  sumFin_congr _ _ (fun cg =>
    hmxFourSubtileRowDot_eq_superTileRowDot (level rb cg) (scale rb cg) (x cg) r)

/-! ## 3. Codec round trips -/

theorem unpackBitByte8_packBitByte8 (bits : Fin 8 → Nat) (j : Fin 8) :
    unpackBitByte8 (packBitByte8 bits) j = bits j % 2 := by
  match j with
  | ⟨0, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨1, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨2, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨3, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨4, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨5, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨6, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega
  | ⟨7, _⟩ => simp only [unpackBitByte8, packBitByte8, Nat.reducePow]; omega

theorem hq4_roundTrip : Hq4RoundTrip := by
  intro codes hc i
  have hi : i.val < 64 := i.isLt
  have lo_eq : codes ⟨2 * (i.val / 2), by omega⟩ = codes i ∨ i.val % 2 = 1 := by
    by_cases h : i.val % 2 = 0
    · exact Or.inl (congrArg codes (Fin.ext (by show 2 * (i.val / 2) = i.val; omega)))
    · exact Or.inr (by omega)
  have hi_eq : codes ⟨2 * (i.val / 2) + 1, by omega⟩ = codes i ∨ i.val % 2 = 0 := by
    by_cases h : i.val % 2 = 1
    · exact Or.inl (congrArg codes (Fin.ext (by show 2 * (i.val / 2) + 1 = i.val; omega)))
    · exact Or.inr (by omega)
  have hlo := hc ⟨2 * (i.val / 2), by omega⟩
  have hhi := hc ⟨2 * (i.val / 2) + 1, by omega⟩
  have hci := hc i
  simp only [Nat.reducePow] at hlo hhi hci
  show (if i.val % 2 == 0 then
          packNibbleByte (codes ⟨2 * (i.val / 2), by omega⟩) (codes ⟨2 * (i.val / 2) + 1, by omega⟩) % 16
        else
          packNibbleByte (codes ⟨2 * (i.val / 2), by omega⟩) (codes ⟨2 * (i.val / 2) + 1, by omega⟩) / 16 % 16) =
       codes i
  simp only [packNibbleByte]
  by_cases h : i.val % 2 = 0
  · simp only [h, BEq.rfl, ite_true]
    rcases lo_eq with e | e
    · omega
    · omega
  · have h' : (i.val % 2 == 0) = false := by simp [h]
    simp only [h', Bool.false_eq_true, ite_false]
    rcases hi_eq with e | e
    · omega
    · omega

/-- Plane `p` byte `b` of a bit-plane codec holds bit `p` of codes `8 b .. 8 b + 7`. -/
theorem planeBit {n : Nat} (codes : Fin 64 → Nat) (i : Fin 64) (p : Nat) (hp : 8 * p + 7 < n)
    (pack : (Fin 64 → Nat) → Fin n → Nat)
    (hpack : ∀ idx : Fin n, pack codes idx =
      packBitByte8 fun j => (codes ⟨8 * (idx.val % 8) + j.val, by omega⟩ / (2 ^ (idx.val / 8))) % 2) :
    unpackBitByte8 (pack codes ⟨8 * p + i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ =
      codes i / 2 ^ p % 2 := by
  rw [hpack, unpackBitByte8_packBitByte8]
  have hrow : (8 * p + i.val / 8) % 8 = i.val / 8 := by omega
  have hpl : (8 * p + i.val / 8) / 8 = p := by omega
  have hidx : codes ⟨8 * ((8 * p + i.val / 8) % 8) + (i.val % 8), by omega⟩ = codes i :=
    congrArg codes (Fin.ext (by show 8 * ((8 * p + i.val / 8) % 8) + i.val % 8 = i.val; omega))
  show codes ⟨8 * ((8 * p + i.val / 8) % 8) + (i.val % 8), by omega⟩ / 2 ^ ((8 * p + i.val / 8) / 8) % 2 % 2 =
    codes i / 2 ^ p % 2
  rw [hidx, hpl, Nat.mod_mod]

theorem hq2_roundTrip : Hq2RoundTrip := by
  intro codes hc i
  have h0 := planeBit codes i 0 (by omega) packHq2Group64 (fun _ => rfl)
  have h1 := planeBit codes i 1 (by omega) packHq2Group64 (fun _ => rfl)
  have hci := hc i
  simp only [Nat.reducePow, Nat.mul_zero, Nat.zero_add, Nat.mul_one, Nat.pow_zero, Nat.div_one] at h0 h1 hci
  show unpackBitByte8 (packHq2Group64 codes ⟨i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ +
      2 * unpackBitByte8 (packHq2Group64 codes ⟨8 + i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ =
    codes i
  rw [h0, h1]
  omega

theorem hq3_roundTrip : Hq3RoundTrip := by
  intro codes hc i
  have h0 := planeBit codes i 0 (by omega) packHq3Group64 (fun _ => rfl)
  have h1 := planeBit codes i 1 (by omega) packHq3Group64 (fun _ => rfl)
  have h2 := planeBit codes i 2 (by omega) packHq3Group64 (fun _ => rfl)
  have hci := hc i
  simp only [Nat.reducePow, Nat.mul_zero, Nat.zero_add, Nat.mul_one, Nat.pow_zero, Nat.div_one] at h0 h1 h2 hci
  show unpackBitByte8 (packHq3Group64 codes ⟨i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ +
      2 * unpackBitByte8 (packHq3Group64 codes ⟨8 + i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ +
      4 * unpackBitByte8 (packHq3Group64 codes ⟨16 + i.val / 8, by omega⟩) ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩ =
    codes i
  rw [h0, h1, h2]
  omega

/-! ## 4. FWHT self-adjointness -/

theorem fwht_dot_comm {k : Nat} (q x : HVec k) :
    HVec.dot q (HVec.fwht x) = HVec.dot (HVec.fwht q) x := by
  induction q with
  | scalar a =>
    cases x with
    | scalar b => rfl
  | node q0 q1 ih0 ih1 =>
    cases x with
    | node x0 x1 =>
      show HVec.dot q0 (HVec.add (HVec.fwht x0) (HVec.fwht x1)) +
           HVec.dot q1 (HVec.sub (HVec.fwht x0) (HVec.fwht x1)) =
           HVec.dot (HVec.add (HVec.fwht q0) (HVec.fwht q1)) x0 +
           HVec.dot (HVec.sub (HVec.fwht q0) (HVec.fwht q1)) x1
      rw [hvec_dot_add_right, hvec_dot_sub_right, hvec_dot_add_left, hvec_dot_sub_left,
        ih0 x0, ih0 x1, ih1 x0, ih1 x1]
      omega

theorem fwht_selfAdjoint : FwhtSelfAdjoint :=
  fun _ q x => fwht_dot_comm q x

/-! ## 5. Mutant refutations -/

/-- Mutant: column-major storage (`(r, c) ↦ 64 c + r`). -/
def colMajorStorageMutant (r c : Fin 64) : Fin 4096 := ⟨64 * c.val + r.val, by omega⟩

theorem colMajorStorageMutant_not_roundTrip : ¬ StorageMapRoundTrip colMajorStorageMutant := by
  intro h
  have := (h.1 ⟨0, by decide⟩ ⟨1, by decide⟩).1
  revert this
  decide

/-- Mutant: `HQ4` packer that swaps the low and high nibble. -/
def packHq4SwappedMutant (codes : Fin 64 → Nat) : Fin 32 → Nat :=
  fun i => packNibbleByte (codes ⟨2 * i.val + 1, by omega⟩) (codes ⟨2 * i.val, by omega⟩)

/-- Single-code witness group: code `0` is `1`, every other code is `0`. -/
def oneHotCodes (v : Nat) : Fin 64 → Nat := fun i => if i.val = 0 then v else 0

theorem hq4SwappedMutant_not_roundTrip :
    ¬ Group64RoundTrip 4 packHq4SwappedMutant unpackHq4Group64 := by
  intro h
  have := h (oneHotCodes 1) (fun i => by unfold oneHotCodes; split <;> decide) ⟨0, by decide⟩
  revert this
  decide

/-- Mutant: `HQ3_HAD` unpacker that drops bit plane 2. -/
def unpackHq3DroppedPlaneMutant (bytes24 : Fin 24 → Nat) (i : Fin 64) : Nat :=
  let b := i.val / 8
  let j : Fin 8 := ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
  unpackBitByte8 (bytes24 ⟨b, by omega⟩) j + 2 * unpackBitByte8 (bytes24 ⟨8 + b, by omega⟩) j

theorem hq3DroppedPlaneMutant_not_roundTrip :
    ¬ Group64RoundTrip 3 packHq3Group64 unpackHq3DroppedPlaneMutant := by
  intro h
  have := h (oneHotCodes 4) (fun i => by unfold oneHotCodes; split <;> decide) ⟨0, by decide⟩
  revert this
  decide

/-- Mutant: non-symmetric butterfly `(lo, hi) ↦ (lo, lo + hi)`. -/
def lowerButterflyMutant : {k : Nat} → HVec k → HVec k
  | 0, .scalar a => .scalar a
  | _ + 1, .node lo hi =>
    let flo := lowerButterflyMutant lo
    let fhi := lowerButterflyMutant hi
    .node flo (HVec.add flo fhi)

theorem lowerButterflyMutant_not_selfAdjoint : ¬ SelfAdjoint lowerButterflyMutant := by
  intro h
  have := h 1 (.node (.scalar 1) (.scalar 0)) (.node (.scalar 0) (.scalar 1))
  revert this
  decide

/-- The witnesses above are not vacuous: the real codecs accept the same one-hot groups. -/
theorem oneHot_roundTrips :
    unpackHq4Group64 (packHq4Group64 (oneHotCodes 1)) ⟨0, by decide⟩ = 1 ∧
    unpackHq3Group64 (packHq3Group64 (oneHotCodes 4)) ⟨0, by decide⟩ = 4 := by
  decide

end LeanInfer.Proofs
