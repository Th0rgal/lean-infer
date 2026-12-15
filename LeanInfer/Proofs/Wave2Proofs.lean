import LeanInfer.Contracts.Wave2
import LeanInfer.Proofs.SwizzleProofs

namespace LeanInfer.Proofs

open LeanInfer.Pack LeanInfer.Contracts

/-!
# `LeanInfer.Proofs.Wave2Proofs` — Wave 2 contract extensions and mutant refutations

Discharges every contract in `LeanInfer.Contracts.Wave2` and refutes at least one mutant
implementation per parameterised contract: column-major storage (`StorageMapRoundTrip` and
`TileStorageSwizzleEquiv`), swapped vertical half (`MultiSuperTileGemvEquiv`), swapped nibbles
(`HQ4`), swapped planes (`HQ2_HAD`), dropped plane (`HQ3_HAD`) and a non-symmetric butterfly
(`SelfAdjoint`). The codec mutant witnesses are one-hot groups that the real codecs round-trip
(`hq4_roundTrip`, `hq2_roundTrip`, `hq3_roundTrip`).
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

theorem tileStorageSwizzleEquiv_holds : TileStorageSwizzleEquiv storageIdx :=
  fun packed scale x r =>
    hmxFourSubtileRowDot_eq_superTileRowDot (fun row col => packed (storageIdx row col)) scale x r

/-- `hmxStorageRowDot` is exactly the schedule constrained by `TileStorageSwizzleEquiv storageIdx`. -/
theorem hmxStorageRowDot_eq_ref (packed : Fin 4096 → Int) (scale : Fin 64 → Int)
    (x : Fin 64 → Int) (r : Fin 64) :
    hmxStorageRowDot packed scale x r =
      scale r * sumFin 64 (fun c => packed ⟨64 * r.val + c.val, by omega⟩ * x c) :=
  tileStorageSwizzleEquiv_holds packed scale x r

/-! ## 2. Multi-super-tile GEMV and zero padding -/

theorem multiSuperTileGemvEquiv_holds : MultiSuperTileGemvEquiv hmxFourSubtileRowDot :=
  fun _ level scale x rb r =>
    sumFin_congr _ _ (fun cg =>
      hmxFourSubtileRowDot_eq_superTileRowDot (level rb cg) (scale rb cg) (x cg) r)

/-- The HMX schedule GEMV is literally `multiSuperTileGemvHmx`, so the contract covers it. -/
theorem multiSuperTileGemvHmx_eq_ref
    (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64) :
    multiSuperTileGemvHmx colTiles level scale x rb r =
      multiSuperTileGemvRef colTiles level scale x rb r :=
  multiSuperTileGemvEquiv_holds colTiles level scale x rb r

theorem zeroPadInert_holds (colTiles cols : Nat) (w x : Fin (64 * colTiles) → Int) :
    ZeroPadInert colTiles cols w x := by
  intro hz
  apply sumFin_congr
  intro c
  by_cases h : c.val < cols
  · simp only [h, ite_true]
  · simp only [h, ite_false, hz c (by omega), Int.zero_mul]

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

/-! ## 4b. Symmetric quadratic-form residual coordinate update -/

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show sumFin n (fun _ => 0) + 0 = 0
    rw [ih]
    rfl

theorem sumFin_add_fn {n : Nat} (f g : Fin n → Int) :
    sumFin n (fun j => f j + g j) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show sumFin n (fun j : Fin n => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ + g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) +
           (f ⟨n, Nat.lt_succ_self n⟩ + g ⟨n, Nat.lt_succ_self n⟩) =
         (sumFin n (fun j : Fin n => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩) +
         (sumFin n (fun j : Fin n => g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + g ⟨n, Nat.lt_succ_self n⟩)
    rw [ih]
    omega

theorem sumFin_sub_fn {n : Nat} (f g : Fin n → Int) :
    sumFin n (fun j => f j - g j) = sumFin n f - sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show sumFin n (fun j : Fin n => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ - g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) +
           (f ⟨n, Nat.lt_succ_self n⟩ - g ⟨n, Nat.lt_succ_self n⟩) =
         (sumFin n (fun j : Fin n => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩) -
         (sumFin n (fun j : Fin n => g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + g ⟨n, Nat.lt_succ_self n⟩)
    rw [ih]
    omega

theorem sumFin_scale {n : Nat} (k : Int) (f : Fin n → Int) :
    sumFin n (fun j => k * f j) = k * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    show sumFin n (fun j : Fin n => k * f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + k * f ⟨n, Nat.lt_succ_self n⟩ =
         k * (sumFin n (fun j : Fin n => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩)
    rw [ih, Int.mul_add]

theorem sumFin_single {n : Nat} (i : Fin n) (x : Int) :
    sumFin n (fun j => if j = i then x else 0) = x := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    show sumFin n (fun j : Fin n => if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) = i then x else 0) +
           (if (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) = i then x else 0) = x
    by_cases hlast : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) = i
    · have hzero : sumFin n (fun j : Fin n =>
          if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) = i then x else 0) = 0 := by
        calc sumFin n (fun j : Fin n =>
               if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) = i then x else 0)
            = sumFin n (fun _ => 0) := by
                refine sumFin_congr _ _ (fun j => ?_)
                have hne : (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) ≠ i := by
                  intro heq
                  have hv : j.val = n := congrArg Fin.val (heq.trans hlast.symm)
                  omega
                simp [hne]
          _ = 0 := sumFin_zero n
      simp [hlast, hzero]
    · have hi' : i.val < n := by
        have hneVal : i.val ≠ n := fun hv => hlast (Fin.ext hv.symm)
        omega
      let iPrev : Fin n := ⟨i.val, hi'⟩
      have hpre : sumFin n (fun j : Fin n =>
          if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) = i then x else 0) =
          sumFin n (fun j : Fin n => if j = iPrev then x else 0) := by
        refine sumFin_congr _ _ (fun j => ?_)
        by_cases hj : j = iPrev
        · subst hj
          have hj' : (⟨iPrev.val, Nat.lt_succ_of_lt iPrev.isLt⟩ : Fin (n + 1)) = i :=
            Fin.ext rfl
          simp only [hj', ite_true]
        · have hj' : (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (n + 1)) ≠ i := by
            intro heq
            apply hj
            apply Fin.ext
            show j.val = i.val
            exact congrArg Fin.val heq
          simp only [hj', hj, ite_false]
      rw [hpre, ih iPrev]
      simp [hlast]

theorem sumFin_split_at {n : Nat} (f : Fin n → Int) (i : Fin n) :
    sumFin n f = f i + sumFin n (fun j => if j = i then 0 else f j) := by
  have hpoint : sumFin n f =
      sumFin n (fun j => (if j = i then f i else 0) + (if j = i then 0 else f j)) := by
    refine sumFin_congr _ _ (fun j => ?_)
    by_cases hj : j = i
    · subst hj; simp
    · simp [hj]
  rw [hpoint, sumFin_add_fn, sumFin_single]

theorem coordResidualDelta_algebra (c d h s : Int) :
    c * (h * c + s) - d * (h * d + s) + (c - d) * s =
      (c - d) * ((c + d) * h + 2 * s) := by
  have lhs_eq :
      c * (h * c + s) - d * (h * d + s) + (c - d) * s =
        c * c * h - d * d * h + (c - d) * (2 * s) := by
    have h1 : c * (h * c + s) = c * c * h + c * s := by
      rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm c h, Int.mul_assoc, Int.mul_comm h (c * c)]
    have h2 : d * (h * d + s) = d * d * h + d * s := by
      rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm d h, Int.mul_assoc, Int.mul_comm h (d * d)]
    have h3 : (c - d) * (2 * s) = (c * s - d * s) + (c - d) * s := by
      have two_s : 2 * s = s + s := by omega
      rw [two_s, Int.mul_add, Int.sub_mul]
    rw [h1, h2, h3]
    omega
  have rhs_eq :
      (c - d) * ((c + d) * h + 2 * s) =
        c * c * h - d * d * h + (c - d) * (2 * s) := by
    rw [Int.mul_add]
    have hdiff : (c - d) * ((c + d) * h) = c * c * h - d * d * h := by
      rw [← Int.mul_assoc, Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm d c,
        Int.sub_mul, Int.add_mul, Int.add_mul]
      omega
    rw [hdiff]
  rw [lhs_eq, rhs_eq]

theorem coordCrossTerm_algebra (da hia c di sa : Int) :
    da * (hia * c + sa) - da * (hia * di + sa) = (c - di) * (hia * da) := by
  rw [Int.mul_add, Int.mul_add]
  have hmul : da * (hia * c) - da * (hia * di) = (c - di) * (hia * da) := by
    rw [Int.sub_mul, ← Int.mul_assoc, ← Int.mul_assoc]
    have h1 : da * hia * c = c * (hia * da) := by
      rw [Int.mul_comm (da * hia) c, Int.mul_comm da hia]
    have h2 : da * hia * di = di * (hia * da) := by
      rw [Int.mul_comm (da * hia) di, Int.mul_comm da hia]
    rw [h1, h2]
  omega

theorem coordResidualDelta_exact : CoordQuadDeltaExact (@coordResidualDelta) := by
  intro n H hsym v q i qi'
  let d : Fin n → Int := fun j => v j - q j
  let c : Int := v i - qi'
  let d' : Fin n → Int := fun j => v j - setCoord q i qi' j
  let S : Fin n → Int := fun a => sumFin n (fun b => if b = i then 0 else H a b * d b)
  have hd'_eq : ∀ j, d' j = if j = i then c else d j := by
    intro j
    show v j - (if j = i then qi' else q j) = if j = i then v i - qi' else v j - q j
    by_cases hj : j = i
    · subst hj; simp
    · simp [hj]
  have hinner_d' : ∀ a, sumFin n (fun b => H a b * d' b) = H a i * c + S a := by
    intro a
    rw [sumFin_split_at (fun b => H a b * d' b) i]
    have hi : d' i = c := by rw [hd'_eq]; simp
    have hrest : sumFin n (fun b => if b = i then 0 else H a b * d' b) = S a := by
      refine sumFin_congr _ _ (fun b => ?_)
      by_cases hb : b = i
      · simp [hb]
      · simp [hb, hd'_eq b]
    rw [hi, hrest]
  have hinner_d : ∀ a, sumFin n (fun b => H a b * d b) = H a i * d i + S a := by
    intro a
    exact sumFin_split_at (fun b => H a b * d b) i
  show quadForm n H d' - quadForm n H d = coordResidualDelta H v q i qi'
  unfold quadForm coordResidualDelta
  rw [← sumFin_sub_fn]
  rw [sumFin_split_at (fun a => d' a * sumFin n (fun b => H a b * d' b) - d a * sumFin n (fun b => H a b * d b)) i]
  have hhead :
      d' i * sumFin n (fun b => H i b * d' b) - d i * sumFin n (fun b => H i b * d b) =
        c * (H i i * c + S i) - d i * (H i i * d i + S i) := by
    have hi : d' i = c := by rw [hd'_eq]; simp
    rw [hi, hinner_d' i, hinner_d i]
  have htail :
      sumFin n (fun a => if a = i then 0 else
        d' a * sumFin n (fun b => H a b * d' b) - d a * sumFin n (fun b => H a b * d b)) =
        (c - d i) * S i := by
    rw [← sumFin_scale (c - d i) (fun a => if a = i then 0 else H i a * d a)]
    refine sumFin_congr _ _ (fun a => ?_)
    by_cases ha : a = i
    · simp [ha]
    · have hda : d' a = d a := by rw [hd'_eq]; simp [ha]
      simp only [ha, ite_false, hda, hinner_d' a, hinner_d a]
      have hsym_ai : H a i = H i a := hsym a i
      rw [hsym_ai]
      exact coordCrossTerm_algebra (d a) (H i a) c (d i) (S a)
  rw [hhead, htail]
  exact coordResidualDelta_algebra c (d i) (H i i) (S i)

/-! ## 5. Mutant refutations -/

/-- Mutant: column-major storage (`(r, c) ↦ 64 c + r`). -/
def colMajorStorageMutant (r c : Fin 64) : Fin 4096 := ⟨64 * c.val + r.val, by omega⟩

/-- Column-major storage is refuted by the storage-order schedule contract as well: with a one-hot
    buffer at storage index `1` (code `(0, 1)` row-major) and a one-hot activation at column `1`,
    the real layout gives `1` while the column-major map reads index `64` and gives `0`. -/
theorem colMajorStorageMutant_not_swizzleEquiv : ¬ TileStorageSwizzleEquiv colMajorStorageMutant := by
  intro h
  have := h (fun i => if i.val = 1 then 1 else 0) (fun _ => 1) (fun c => if c.val = 1 then 1 else 0)
    ⟨0, by decide⟩
  rw [hmxFourSubtileRowDot_eq_superTileRowDot] at this
  revert this
  decide

/-- Mutant: HMX schedule that reads the wrong vertical `32`-row half (`qr ↦ 1 - qr`). -/
def swappedHalfRowDotMutant (level : Fin 64 → Fin 64 → Int) (scale : Fin 64 → Int)
    (x : Fin 64 → Int) (r : Fin 64) : Int :=
  let qr : Fin 2 := ⟨1 - r.val / 32, by omega⟩
  let lr : Fin 32 := ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩
  scale r * hmxSubtile32x32CroutonRow level x qr ⟨0, by decide⟩ lr +
    scale r * hmxSubtile32x32CroutonRow level x qr ⟨1, by decide⟩ lr

theorem swappedHalfRowDotMutant_not_gemvEquiv : ¬ MultiSuperTileGemvEquiv swappedHalfRowDotMutant := by
  intro h
  have := h 1 (fun _ _ r _ => if r.val = 0 then 1 else 0) (fun _ _ _ => 1) (fun _ _ => 1) 0 ⟨0, by decide⟩
  revert this
  decide

theorem colMajorStorageMutant_not_roundTrip : ¬ StorageMapRoundTrip colMajorStorageMutant := by
  intro h
  have := (h.1 ⟨0, by decide⟩ ⟨1, by decide⟩).1
  revert this
  decide

/-- Mutant: `HQ4` packer that swaps the low and high nibble. -/
def packHq4SwappedMutant (codes : Fin 64 → Nat) : Fin 32 → Nat :=
  fun i => packNibbleByte (codes ⟨2 * i.val + 1, by omega⟩) (codes ⟨2 * i.val, by omega⟩)

/-- Single-code witness group: code `0` is `v`, every other code is `0`. -/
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

/-- Mutant: `HQ2_HAD` unpacker that reads plane 1 as the low bit and plane 0 as the high bit. -/
def unpackHq2SwappedPlaneMutant (bytes16 : Fin 16 → Nat) (i : Fin 64) : Nat :=
  let b := i.val / 8
  let j : Fin 8 := ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
  unpackBitByte8 (bytes16 ⟨8 + b, by omega⟩) j + 2 * unpackBitByte8 (bytes16 ⟨b, by omega⟩) j

theorem hq2SwappedPlaneMutant_not_roundTrip :
    ¬ Group64RoundTrip 2 packHq2Group64 unpackHq2SwappedPlaneMutant := by
  intro h
  have := h (oneHotCodes 1) (fun i => by unfold oneHotCodes; split <;> decide) ⟨0, by decide⟩
  revert this
  decide

theorem lowerButterflyMutant_not_selfAdjoint : ¬ SelfAdjoint lowerButterflyMutant := by
  intro h
  have := h 1 (.node (.scalar 1) (.scalar 0)) (.node (.scalar 0) (.scalar 1))
  revert this
  decide

/-- Mutant (historical `Packer.refineCodesDense` bug): substitutes the candidate reconstruction
    `qi'` (`s · level(u)`) instead of the candidate error residual `vᵢ - qi'` into the increment. -/
def coordReconBugMutant {n : Nat} (H : Fin n → Fin n → Int) (v q : Fin n → Int)
    (i : Fin n) (qi' : Int) : Int :=
  let d : Fin n → Int := fun j => v j - q j
  let di := d i
  let cross := sumFin n (fun j => if j = i then 0 else H i j * d j)
  (qi' - di) * ((qi' + di) * H i i + 2 * cross)

theorem coordReconBugMutant_not_exact : ¬ CoordQuadDeltaExact (@coordReconBugMutant) := by
  intro h
  let H2 : Fin 2 → Fin 2 → Int := fun a b => if a = b then 2 else 1
  have hsym : ∀ a b : Fin 2, H2 a b = H2 b a := by decide
  have := h 2 H2 hsym (fun _ => 3) (fun _ => 1) ⟨0, by decide⟩ 2
  revert this
  decide

end LeanInfer.Proofs
