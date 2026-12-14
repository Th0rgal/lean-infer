import LeanInfer.Spec

namespace LeanInfer.Proofs

open LeanInfer.Pack

/-!
# `LeanInfer.Proofs.SwizzleProofs` — Wave 2 Tile-Swizzle & Walsh-Hadamard Soundness

Kernel-checked (`0 sorryAx`, `0 native_decide`) proofs that:

1. `sumFin` splits additively over index concatenation and over `m x n` index grids.
2. The HMX `2 x 2` (`4 x 32x32`) crouton schedule with depth-4 K-chunk accumulation computes
   exactly the row-major `64 x 64` super-tile dot product (`TileSwizzleEquiv`).
3. The exact integer Fast Walsh-Hadamard Transform satisfies `H (H v) = 2^k v` (`FwhtInvolution`)
   and preserves inner products up to the `2^k` scale factor (`FwhtInnerProductInvariant`),
   which is the soundness core of `HQ2_HAD` / `HQ3_HAD` rotated bit-plane quantization.
-/

/-! ## 1. Index arithmetic helpers -/

theorem fin64_row (qr : Fin 2) (lr : Fin 32) : 32 * qr.val + lr.val < 64 := by
  have h : 32 * qr.val ≤ 32 := by
    have hq : qr.val ≤ 1 := Nat.le_of_lt_succ qr.isLt
    have := Nat.mul_le_mul_left 32 hq
    omega
  omega

theorem fin64_idx (qc : Fin 2) (v : Nat) (hv : v < 32) : 32 * qc.val + v < 64 := by
  have h : 32 * qc.val ≤ 32 := by
    have hq : qc.val ≤ 1 := Nat.le_of_lt_succ qc.isLt
    have := Nat.mul_le_mul_left 32 hq
    omega
  omega

theorem chunk32_idx (kc : Fin 8) (ki : Fin 4) : 4 * kc.val + ki.val < 32 := by
  have h : 4 * kc.val ≤ 28 := by
    have hk : kc.val ≤ 7 := Nat.le_of_lt_succ kc.isLt
    have := Nat.mul_le_mul_left 4 hk
    omega
  omega

theorem grid_idx {m n : Nat} (a : Fin m) (b : Fin n) : n * a.val + b.val < m * n := by
  have h1 : n * a.val + b.val < n * a.val + n := Nat.add_lt_add_left b.isLt (n * a.val)
  have h2 : n * a.val + n = n * (a.val + 1) := (Nat.mul_succ n a.val).symm
  have h3 : n * (a.val + 1) ≤ n * m := Nat.mul_le_mul_left n (Nat.succ_le_of_lt a.isLt)
  have h4 : n * m = m * n := Nat.mul_comm n m
  omega

/-! ## 2. `sumFin` structural lemmas -/

theorem sumFin_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h1 :
        sumFin n (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
        sumFin n (fun i : Fin n => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) :=
      ih (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
         (fun i : Fin n => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
         (fun i : Fin n => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    have h2 : f ⟨n, Nat.lt_succ_self n⟩ = g ⟨n, Nat.lt_succ_self n⟩ := h ⟨n, Nat.lt_succ_self n⟩
    show sumFin n (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩ =
         sumFin n (fun i : Fin n => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + g ⟨n, Nat.lt_succ_self n⟩
    rw [h1, h2]

/-- Additive split of `sumFin (n + k)` into the first `n` and the last `k` indices. -/
theorem sumFin_add (n k : Nat) (f : Fin (n + k) → Int) :
    sumFin (n + k) f =
      sumFin n (fun i : Fin n => f ⟨i.val, by omega⟩) +
      sumFin k (fun j : Fin k => f ⟨n + j.val, by omega⟩) := by
  induction k with
  | zero =>
    have h : sumFin (n + 0) f = sumFin n (fun i : Fin n => f ⟨i.val, by omega⟩) := rfl
    rw [h]
    simp [sumFin]
  | succ k ih =>
    have h1 : sumFin (n + (k + 1)) f =
        sumFin (n + k) (fun i : Fin (n + k) => f ⟨i.val, by omega⟩) + f ⟨n + k, by omega⟩ := rfl
    rw [h1]
    rw [ih (fun i : Fin (n + k) => f ⟨i.val, by omega⟩)]
    have h2 : sumFin (k + 1) (fun j : Fin (k + 1) => f ⟨n + j.val, by omega⟩) =
        sumFin k (fun j : Fin k => f ⟨n + j.val, by omega⟩) + f ⟨n + k, by omega⟩ := rfl
    rw [h2]
    simp only [Int.add_assoc]

/-- `sumFin` over an `m x n` index grid equals the nested `m`-then-`n` sum (`Nat`-indexed form). -/
theorem sumFin_grid (m n : Nat) (f : Nat → Int) :
    sumFin (m * n) (fun c : Fin (m * n) => f c.val) =
      sumFin m (fun a : Fin m => sumFin n (fun b : Fin n => f (n * a.val + b.val))) := by
  induction m with
  | zero =>
    rw [Nat.zero_mul]
    rfl
  | succ m ih =>
    have lhsEq : sumFin ((m + 1) * n) (fun c : Fin ((m + 1) * n) => f c.val) =
        sumFin (m * n) (fun i : Fin (m * n) => f i.val) +
        sumFin n (fun j : Fin n => f (m * n + j.val)) := by
      have e : sumFin ((m + 1) * n) (fun c : Fin ((m + 1) * n) => f c.val) =
          sumFin (m * n + n) (fun c : Fin (m * n + n) => f c.val) := by
        rw [Nat.succ_mul m n]
      rw [e]
      exact sumFin_add (m * n) n (fun c : Fin (m * n + n) => f c.val)
    rw [lhsEq]
    have rhsEq : sumFin (m + 1) (fun a : Fin (m + 1) => sumFin n (fun b : Fin n => f (n * a.val + b.val))) =
        sumFin m (fun a : Fin m => sumFin n (fun b : Fin n => f (n * a.val + b.val))) +
        sumFin n (fun b : Fin n => f (n * m + b.val)) := rfl
    rw [rhsEq]
    rw [ih]
    have tail : sumFin n (fun j : Fin n => f (m * n + j.val)) =
        sumFin n (fun b : Fin n => f (n * m + b.val)) := by
      refine sumFin_congr _ _ (fun j => ?_)
      show f (m * n + j.val) = f (n * m + j.val)
      rw [Nat.mul_comm m n]
    rw [tail]

/-- A `dite` with a known-true condition reduces to the positive branch. -/
theorem dite_pos_eq {p : Prop} [Decidable p] (hp : p) (a : p → Int) (b : Int) :
    a hp = (if h : p then a h else b) := by
  simp [hp]

/-- `sumFin` over an `m x n` index grid equals the nested `m`-then-`n` sum. -/
theorem sumFin_mul (m n : Nat) (f : Fin (m * n) → Int) :
    sumFin (m * n) f =
      sumFin m (fun a : Fin m => sumFin n (fun b : Fin n => f ⟨n * a.val + b.val, grid_idx a b⟩)) := by
  have key := sumFin_grid m n (fun v => if h : v < m * n then f ⟨v, h⟩ else 0)
  calc sumFin (m * n) f
      = sumFin (m * n) (fun c : Fin (m * n) => if h : c.val < m * n then f ⟨c.val, h⟩ else 0) :=
        sumFin_congr _ _ (fun c => dite_pos_eq c.isLt (fun h => f ⟨c.val, h⟩) 0)
    _ = sumFin m (fun a : Fin m => sumFin n (fun b : Fin n =>
          if h : n * a.val + b.val < m * n then f ⟨n * a.val + b.val, h⟩ else 0)) := key
    _ = sumFin m (fun a : Fin m => sumFin n (fun b : Fin n => f ⟨n * a.val + b.val, grid_idx a b⟩)) :=
        sumFin_congr _ _ (fun a => sumFin_congr _ _ (fun b =>
          (dite_pos_eq (grid_idx a b) (fun h => f ⟨n * a.val + b.val, h⟩) 0).symm))

/-! ## 3. HMX `4 x 32x32` crouton schedule equals the row-major `64 x 64` super-tile dot -/

/-- Depth-4 K-chunk accumulation (`8` chunks x `4` MACs) equals the plain 32-term sum. -/
theorem chunk32_eq_fin (g : Fin 32 → Int) :
    sumFin 8 (fun kc : Fin 8 => sumFin 4 (fun ki : Fin 4 => g ⟨4 * kc.val + ki.val, chunk32_idx kc ki⟩)) =
      sumFin 32 g := by
  have key := sumFin_grid 8 4 (fun v => if h : v < 32 then g ⟨v, h⟩ else 0)
  calc sumFin 8 (fun kc : Fin 8 => sumFin 4 (fun ki : Fin 4 => g ⟨4 * kc.val + ki.val, chunk32_idx kc ki⟩))
      = sumFin 8 (fun a : Fin 8 => sumFin 4 (fun b : Fin 4 =>
          if h : 4 * a.val + b.val < 32 then g ⟨4 * a.val + b.val, h⟩ else 0)) :=
        sumFin_congr _ _ (fun kc => sumFin_congr _ _ (fun ki =>
          dite_pos_eq (chunk32_idx kc ki) (fun h => g ⟨4 * kc.val + ki.val, h⟩) 0))
    _ = sumFin 32 (fun c : Fin 32 => if h : c.val < 32 then g ⟨c.val, h⟩ else 0) := key.symm
    _ = sumFin 32 g := sumFin_congr _ _ (fun c => (dite_pos_eq c.isLt (fun h => g ⟨c.val, h⟩) 0).symm)

/-- One `32 x 32` HMX crouton sub-tile `(qr, qc)` accumulated in depth-4 K-chunks computes the
    plain 32-term column-window sum. -/
theorem hmxSubtile32x32CroutonRow_eq
    (level : Fin 64 → Fin 64 → Int) (x : Fin 64 → Int) (qr qc : Fin 2) (lr : Fin 32) :
    hmxSubtile32x32CroutonRow level x qr qc lr =
      sumFin 32 (fun i : Fin 32 =>
        level ⟨32 * qr.val + lr.val, fin64_row qr lr⟩ ⟨32 * qc.val + i.val, fin64_idx qc i.val i.isLt⟩ *
        x ⟨32 * qc.val + i.val, fin64_idx qc i.val i.isLt⟩) :=
  chunk32_eq_fin (fun i : Fin 32 =>
    level ⟨32 * qr.val + lr.val, fin64_row qr lr⟩ ⟨32 * qc.val + i.val, fin64_idx qc i.val i.isLt⟩ *
    x ⟨32 * qc.val + i.val, fin64_idx qc i.val i.isLt⟩)

/-- **`TileSwizzleEquiv`**: the HMX `2 x 2` crouton schedule (`32 x 32` sub-tiles, depth-4 K-chunks,
    inline row scale) computes exactly the row-major `64 x 64` super-tile dot product. -/
theorem hmxFourSubtileRowDot_eq_superTileRowDot
    (level : Fin 64 → Fin 64 → Int) (scale : Fin 64 → Int) (x : Fin 64 → Int) (r : Fin 64) :
    hmxFourSubtileRowDot level scale x r = superTileRowDot level scale x r := by
  have hrow : (⟨32 * (⟨r.val / 32, by omega⟩ : Fin 2).val +
      (⟨r.val % 32, Nat.mod_lt _ (by decide)⟩ : Fin 32).val,
      fin64_row ⟨r.val / 32, by omega⟩ ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩⟩ : Fin 64) = r := by
    apply Fin.ext
    show 32 * (r.val / 32) + r.val % 32 = r.val
    omega
  have hl :
      hmxSubtile32x32CroutonRow level x ⟨r.val / 32, by omega⟩ ⟨0, by decide⟩
        ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩ =
      sumFin 32 (fun i : Fin 32 => level r ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩) := by
    have h1 := hmxSubtile32x32CroutonRow_eq level x ⟨r.val / 32, by omega⟩ ⟨0, by decide⟩
      ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩
    rw [h1]
    refine sumFin_congr _ _ (fun i => ?_)
    have hidx : (⟨32 * (⟨0, by decide⟩ : Fin 2).val + i.val,
        fin64_idx ⟨0, by decide⟩ i.val i.isLt⟩ : Fin 64) =
        ⟨i.val, by omega⟩ := by
      apply Fin.ext
      show 32 * 0 + i.val = i.val
      omega
    rw [hidx, hrow]
  have hr :
      hmxSubtile32x32CroutonRow level x ⟨r.val / 32, by omega⟩ ⟨1, by decide⟩
        ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩ =
      sumFin 32 (fun i : Fin 32 => level r ⟨32 + i.val, by omega⟩ * x ⟨32 + i.val, by omega⟩) := by
    have h1 := hmxSubtile32x32CroutonRow_eq level x ⟨r.val / 32, by omega⟩ ⟨1, by decide⟩
      ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩
    rw [h1]
    refine sumFin_congr _ _ (fun i => ?_)
    have hidx : (⟨32 * (⟨1, by decide⟩ : Fin 2).val + i.val,
        fin64_idx ⟨1, by decide⟩ i.val i.isLt⟩ : Fin 64) =
        ⟨32 + i.val, by omega⟩ := by
      apply Fin.ext
      show 32 * 1 + i.val = 32 + i.val
      omega
    rw [hidx, hrow]
  have h64 :
      sumFin 64 (fun c : Fin 64 => level r c * x c) =
        sumFin 32 (fun i : Fin 32 => level r ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩) +
        sumFin 32 (fun i : Fin 32 => level r ⟨32 + i.val, by omega⟩ * x ⟨32 + i.val, by omega⟩) :=
    sumFin_add 32 32 (fun c : Fin 64 => level r c * x c)
  show scale r * (hmxSubtile32x32CroutonRow level x ⟨r.val / 32, by omega⟩ ⟨0, by decide⟩
        ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩) +
      scale r * (hmxSubtile32x32CroutonRow level x ⟨r.val / 32, by omega⟩ ⟨1, by decide⟩
        ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩) =
      scale r * sumFin 64 (fun c : Fin 64 => level r c * x c)
  rw [hl, hr, h64]
  exact (Int.mul_add (scale r)
    (sumFin 32 (fun i : Fin 32 => level r ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩))
    (sumFin 32 (fun i : Fin 32 => level r ⟨32 + i.val, by omega⟩ * x ⟨32 + i.val, by omega⟩))).symm

/-! ## 4. `HVec` algebraic lemmas -/

theorem hvec_scale_two {k : Nat} (a : HVec k) : HVec.scale 2 a = HVec.add a a := by
  induction a with
  | scalar v => exact congrArg HVec.scalar (by omega : (2 : Int) * v = v + v)
  | node a0 a1 ih0 ih1 =>
    show HVec.node (HVec.scale 2 a0) (HVec.scale 2 a1) = HVec.node (HVec.add a0 a0) (HVec.add a1 a1)
    rw [ih0, ih1]

theorem hvec_scale_mul {k : Nat} (s t : Int) (a : HVec k) :
    HVec.scale s (HVec.scale t a) = HVec.scale (s * t) a := by
  induction a with
  | scalar v => exact congrArg HVec.scalar (Int.mul_assoc s t v).symm
  | node a0 a1 ih0 ih1 =>
    show HVec.node (HVec.scale s (HVec.scale t a0)) (HVec.scale s (HVec.scale t a1)) =
         HVec.node (HVec.scale (s * t) a0) (HVec.scale (s * t) a1)
    rw [ih0, ih1]

theorem hvec_add_add_sub {k : Nat} (a b : HVec k) :
    HVec.add (HVec.add a b) (HVec.sub a b) = HVec.scale 2 a := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => exact congrArg HVec.scalar (by omega : (v + w) + (v - w) = (2 : Int) * v)
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node (HVec.add (HVec.add a0 b0) (HVec.sub a0 b0))
                      (HVec.add (HVec.add a1 b1) (HVec.sub a1 b1)) =
           HVec.node (HVec.scale 2 a0) (HVec.scale 2 a1)
      rw [ih0, ih1]

theorem hvec_sub_add_sub {k : Nat} (a b : HVec k) :
    HVec.sub (HVec.add a b) (HVec.sub a b) = HVec.scale 2 b := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => exact congrArg HVec.scalar (by omega : (v + w) - (v - w) = (2 : Int) * w)
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node (HVec.sub (HVec.add a0 b0) (HVec.sub a0 b0))
                      (HVec.sub (HVec.add a1 b1) (HVec.sub a1 b1)) =
           HVec.node (HVec.scale 2 b0) (HVec.scale 2 b1)
      rw [ih0, ih1]

theorem hvec_add_add_comm {k : Nat} (a b c d : HVec k) :
    HVec.add (HVec.add a b) (HVec.add c d) = HVec.add (HVec.add a c) (HVec.add b d) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u =>
        cases d with
        | scalar z => exact congrArg HVec.scalar (by omega : (v + w) + (u + z) = (v + u) + (w + z))
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        cases d with
        | node d0 d1 =>
          show HVec.node (HVec.add (HVec.add a0 b0) (HVec.add c0 d0))
                          (HVec.add (HVec.add a1 b1) (HVec.add c1 d1)) =
               HVec.node (HVec.add (HVec.add a0 c0) (HVec.add b0 d0))
                          (HVec.add (HVec.add a1 c1) (HVec.add b1 d1))
          rw [ih0, ih1]

theorem hvec_sub_add_add {k : Nat} (a b c d : HVec k) :
    HVec.sub (HVec.add a b) (HVec.add c d) = HVec.add (HVec.sub a c) (HVec.sub b d) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u =>
        cases d with
        | scalar z => exact congrArg HVec.scalar (by omega : (v + w) - (u + z) = (v - u) + (w - z))
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        cases d with
        | node d0 d1 =>
          show HVec.node (HVec.sub (HVec.add a0 b0) (HVec.add c0 d0))
                          (HVec.sub (HVec.add a1 b1) (HVec.add c1 d1)) =
               HVec.node (HVec.add (HVec.sub a0 c0) (HVec.sub b0 d0))
                          (HVec.add (HVec.sub a1 c1) (HVec.sub b1 d1))
          rw [ih0, ih1]

theorem hvec_add_sub_sub {k : Nat} (a b c d : HVec k) :
    HVec.add (HVec.sub a b) (HVec.sub c d) = HVec.sub (HVec.add a c) (HVec.add b d) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u =>
        cases d with
        | scalar z => exact congrArg HVec.scalar (by omega : (v - w) + (u - z) = (v + u) - (w + z))
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        cases d with
        | node d0 d1 =>
          show HVec.node (HVec.add (HVec.sub a0 b0) (HVec.sub c0 d0))
                          (HVec.add (HVec.sub a1 b1) (HVec.sub c1 d1)) =
               HVec.node (HVec.sub (HVec.add a0 c0) (HVec.add b0 d0))
                          (HVec.sub (HVec.add a1 c1) (HVec.add b1 d1))
          rw [ih0, ih1]

theorem hvec_sub_sub_sub {k : Nat} (a b c d : HVec k) :
    HVec.sub (HVec.sub a b) (HVec.sub c d) = HVec.sub (HVec.sub a c) (HVec.sub b d) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u =>
        cases d with
        | scalar z => exact congrArg HVec.scalar (by omega : (v - w) - (u - z) = (v - u) - (w - z))
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        cases d with
        | node d0 d1 =>
          show HVec.node (HVec.sub (HVec.sub a0 b0) (HVec.sub c0 d0))
                          (HVec.sub (HVec.sub a1 b1) (HVec.sub c1 d1)) =
               HVec.node (HVec.sub (HVec.sub a0 c0) (HVec.sub b0 d0))
                          (HVec.sub (HVec.sub a1 c1) (HVec.sub b1 d1))
          rw [ih0, ih1]

theorem hvec_add_scale {k : Nat} (s : Int) (a b : HVec k) :
    HVec.add (HVec.scale s a) (HVec.scale s b) = HVec.scale s (HVec.add a b) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => exact congrArg HVec.scalar (Int.mul_add s v w).symm
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node (HVec.add (HVec.scale s a0) (HVec.scale s b0))
                      (HVec.add (HVec.scale s a1) (HVec.scale s b1)) =
           HVec.node (HVec.scale s (HVec.add a0 b0)) (HVec.scale s (HVec.add a1 b1))
      rw [ih0, ih1]

theorem hvec_sub_scale {k : Nat} (s : Int) (a b : HVec k) :
    HVec.sub (HVec.scale s a) (HVec.scale s b) = HVec.scale s (HVec.sub a b) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => exact congrArg HVec.scalar (Int.mul_sub s v w).symm
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node (HVec.sub (HVec.scale s a0) (HVec.scale s b0))
                      (HVec.sub (HVec.scale s a1) (HVec.scale s b1)) =
           HVec.node (HVec.scale s (HVec.sub a0 b0)) (HVec.scale s (HVec.sub a1 b1))
      rw [ih0, ih1]

/-! ## 5. Fast Walsh-Hadamard Transform soundness -/

theorem fwht_add {k : Nat} (a b : HVec k) :
    HVec.fwht (HVec.add a b) = HVec.add (HVec.fwht a) (HVec.fwht b) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => rfl
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node
             (HVec.add (HVec.fwht (HVec.add a0 b0)) (HVec.fwht (HVec.add a1 b1)))
             (HVec.sub (HVec.fwht (HVec.add a0 b0)) (HVec.fwht (HVec.add a1 b1))) =
           HVec.node
             (HVec.add (HVec.add (HVec.fwht a0) (HVec.fwht a1))
                       (HVec.add (HVec.fwht b0) (HVec.fwht b1)))
             (HVec.add (HVec.sub (HVec.fwht a0) (HVec.fwht a1))
                       (HVec.sub (HVec.fwht b0) (HVec.fwht b1)))
      rw [ih0, ih1]
      rw [hvec_add_add_comm, hvec_add_sub_sub]

theorem fwht_sub {k : Nat} (a b : HVec k) :
    HVec.fwht (HVec.sub a b) = HVec.sub (HVec.fwht a) (HVec.fwht b) := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w => rfl
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      show HVec.node
             (HVec.add (HVec.fwht (HVec.sub a0 b0)) (HVec.fwht (HVec.sub a1 b1)))
             (HVec.sub (HVec.fwht (HVec.sub a0 b0)) (HVec.fwht (HVec.sub a1 b1))) =
           HVec.node
             (HVec.sub (HVec.add (HVec.fwht a0) (HVec.fwht a1))
                       (HVec.add (HVec.fwht b0) (HVec.fwht b1)))
             (HVec.sub (HVec.sub (HVec.fwht a0) (HVec.fwht a1))
                       (HVec.sub (HVec.fwht b0) (HVec.fwht b1)))
      rw [ih0, ih1]
      rw [hvec_sub_add_add, hvec_sub_sub_sub]

theorem fwht_scale {k : Nat} (s : Int) (a : HVec k) :
    HVec.fwht (HVec.scale s a) = HVec.scale s (HVec.fwht a) := by
  induction a with
  | scalar v => rfl
  | node a0 a1 ih0 ih1 =>
    show HVec.node (HVec.add (HVec.fwht (HVec.scale s a0)) (HVec.fwht (HVec.scale s a1)))
                    (HVec.sub (HVec.fwht (HVec.scale s a0)) (HVec.fwht (HVec.scale s a1))) =
         HVec.node (HVec.scale s (HVec.add (HVec.fwht a0) (HVec.fwht a1)))
                    (HVec.scale s (HVec.sub (HVec.fwht a0) (HVec.fwht a1)))
    rw [ih0, ih1, hvec_add_scale, hvec_sub_scale]

/-- **`FwhtInvolution`**: the unnormalized integer FWHT is an involution up to the `2^k` factor. -/
theorem fwht_fwht {k : Nat} (v : HVec k) :
    HVec.fwht (HVec.fwht v) = HVec.scale (pow2 k) v := by
  induction v with
  | scalar a => exact congrArg HVec.scalar (by simp [pow2] : a = pow2 0 * a)
  | @node k lo hi ihlo ihhi =>
    show HVec.node
           (HVec.add (HVec.fwht (HVec.add (HVec.fwht lo) (HVec.fwht hi)))
                     (HVec.fwht (HVec.sub (HVec.fwht lo) (HVec.fwht hi))))
           (HVec.sub (HVec.fwht (HVec.add (HVec.fwht lo) (HVec.fwht hi)))
                     (HVec.fwht (HVec.sub (HVec.fwht lo) (HVec.fwht hi)))) =
         HVec.node (HVec.scale (pow2 (k + 1)) lo) (HVec.scale (pow2 (k + 1)) hi)
    rw [fwht_add, fwht_sub, ihlo, ihhi]
    rw [hvec_add_add_sub, hvec_sub_add_sub]
    rw [hvec_scale_mul, hvec_scale_mul]
    rfl

/-! ## 6. Inner-product invariance -/

theorem hvec_dot_add_left {k : Nat} (a b c : HVec k) :
    HVec.dot (HVec.add a b) c = HVec.dot a c + HVec.dot b c := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u => exact Int.add_mul v w u
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        show HVec.dot (HVec.add a0 b0) c0 + HVec.dot (HVec.add a1 b1) c1 =
             (HVec.dot a0 c0 + HVec.dot a1 c1) + (HVec.dot b0 c0 + HVec.dot b1 c1)
        rw [ih0, ih1]
        omega

theorem hvec_dot_add_right {k : Nat} (a b c : HVec k) :
    HVec.dot a (HVec.add b c) = HVec.dot a b + HVec.dot a c := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u => exact Int.mul_add v w u
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        show HVec.dot a0 (HVec.add b0 c0) + HVec.dot a1 (HVec.add b1 c1) =
             (HVec.dot a0 b0 + HVec.dot a1 b1) + (HVec.dot a0 c0 + HVec.dot a1 c1)
        rw [ih0, ih1]
        omega

theorem hvec_dot_sub_left {k : Nat} (a b c : HVec k) :
    HVec.dot (HVec.sub a b) c = HVec.dot a c - HVec.dot b c := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u => exact Int.sub_mul v w u
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        show HVec.dot (HVec.sub a0 b0) c0 + HVec.dot (HVec.sub a1 b1) c1 =
             (HVec.dot a0 c0 + HVec.dot a1 c1) - (HVec.dot b0 c0 + HVec.dot b1 c1)
        rw [ih0, ih1]
        omega

theorem hvec_dot_sub_right {k : Nat} (a b c : HVec k) :
    HVec.dot a (HVec.sub b c) = HVec.dot a b - HVec.dot a c := by
  induction a with
  | scalar v =>
    cases b with
    | scalar w =>
      cases c with
      | scalar u => exact Int.mul_sub v w u
  | node a0 a1 ih0 ih1 =>
    cases b with
    | node b0 b1 =>
      cases c with
      | node c0 c1 =>
        show HVec.dot a0 (HVec.sub b0 c0) + HVec.dot a1 (HVec.sub b1 c1) =
             (HVec.dot a0 b0 + HVec.dot a1 b1) - (HVec.dot a0 c0 + HVec.dot a1 c1)
        rw [ih0, ih1]
        omega

/-- Butterfly inner-product identity: the two FWHT halves contribute exactly `2 * (lo·lo' + hi·hi')`. -/
theorem hvec_dot_butterfly {k : Nat} (a0 a1 b0 b1 : HVec k) :
    HVec.dot (HVec.add a0 a1) (HVec.add b0 b1) +
      HVec.dot (HVec.sub a0 a1) (HVec.sub b0 b1) =
    2 * (HVec.dot a0 b0 + HVec.dot a1 b1) := by
  rw [hvec_dot_add_left, hvec_dot_sub_left]
  simp only [hvec_dot_add_right, hvec_dot_sub_right]
  omega

/-- **`FwhtInnerProductInvariant`**: rotating both operands by the unnormalized FWHT preserves the
    inner product up to the `2^k` scale factor (the exact soundness core of `HQ2_HAD` / `HQ3_HAD`). -/
theorem fwht_dot {k : Nat} (w x : HVec k) :
    HVec.dot (HVec.fwht w) (HVec.fwht x) = pow2 k * HVec.dot w x := by
  induction w with
  | scalar a =>
    cases x with
    | scalar b =>
      show a * b = pow2 0 * (a * b)
      simp [pow2]
  | @node k w0 w1 ihw0 ihw1 =>
    cases x with
    | node x0 x1 =>
      show HVec.dot (HVec.add (HVec.fwht w0) (HVec.fwht w1))
                    (HVec.add (HVec.fwht x0) (HVec.fwht x1)) +
           HVec.dot (HVec.sub (HVec.fwht w0) (HVec.fwht w1))
                    (HVec.sub (HVec.fwht x0) (HVec.fwht x1)) =
           pow2 (k + 1) * (HVec.dot w0 x0 + HVec.dot w1 x1)
      rw [hvec_dot_butterfly]
      rw [ihw0, ihw1]
      have hmul : pow2 k * HVec.dot w0 x0 + pow2 k * HVec.dot w1 x1 =
          pow2 k * (HVec.dot w0 x0 + HVec.dot w1 x1) :=
        (Int.mul_add (pow2 k) (HVec.dot w0 x0) (HVec.dot w1 x1)).symm
      rw [hmul]
      show 2 * (pow2 k * (HVec.dot w0 x0 + HVec.dot w1 x1)) =
           pow2 (k + 1) * (HVec.dot w0 x0 + HVec.dot w1 x1)
      exact (Int.mul_assoc 2 (pow2 k) (HVec.dot w0 x0 + HVec.dot w1 x1)).symm

/-! ## 7. Wave 2 contract instantiation (`LeanInfer.Spec` propositions) -/

/-- `LeanInfer.Spec.TileSwizzleEquiv` holds for every row of every `64 x 64` super-tile. -/
theorem tileSwizzleEquiv_holds
    (level : Fin 64 → Fin 64 → Int) (scale : Fin 64 → Int) (x : Fin 64 → Int) (r : Fin 64) :
    LeanInfer.Spec.TileSwizzleEquiv level scale x r :=
  hmxFourSubtileRowDot_eq_superTileRowDot level scale x r

/-- `LeanInfer.Spec.FwhtInvolution` holds for every power-of-two dimension `2^k`. -/
theorem fwhtInvolution_holds (k : Nat) (v : HVec k) : LeanInfer.Spec.FwhtInvolution k v :=
  fwht_fwht v

/-- `LeanInfer.Spec.FwhtInnerProductInvariant` holds for every power-of-two dimension `2^k`. -/
theorem fwhtInnerProductInvariant_holds (k : Nat) (w x : HVec k) :
    LeanInfer.Spec.FwhtInnerProductInvariant k w x :=
  fwht_dot w x

/-- Four SDOT instructions accumulate four groups per lane. Reducing the
    four lane totals counts each of the 64 integer products exactly once. -/
theorem sdot64_reduction (product : Nat → Int) :
    sumFin 4 (fun lane => sumFin 4 (fun block => sumFin 4 (fun k =>
      product (16 * block.val + (4 * lane.val + k.val))))) =
    sumFin 64 (fun k => product k.val) := by
  let group := fun (block lane : Fin 4) =>
    sumFin 4 (fun k => product (16 * block.val + (4 * lane.val + k.val)))
  have transpose (f : Fin 4 → Fin 4 → Int) :
      sumFin 4 (fun j => sumFin 4 (fun i => f i j)) =
      sumFin 4 (fun i => sumFin 4 (fun j => f i j)) := by
    simp only [sumFin, Int.zero_add]
    ac_rfl
  refine (transpose group).trans ?_
  refine Eq.trans ?_ (sumFin_grid 4 16 product).symm
  refine sumFin_congr _ _ (fun block => ?_)
  exact (sumFin_grid 4 4 (fun i => product (16 * block.val + i))).symm

/-- Exchange off-diagonal bits of a packed eight-by-eight matrix. -/
def transposeExchange (u mask : BitVec 64) (shift : Nat) : BitVec 64 :=
  let t := (u ^^^ (u >>> shift)) &&& mask
  u ^^^ (t ^^^ (t <<< shift))

/-- The three exchanges send every individual bit of every plane to
    the corresponding bit of its column byte. -/
theorem hq8_transpose_basis : ∀ i : Fin 64,
    let x := (1 : BitVec 64) <<< i.val
    let a := transposeExchange x 0x00aa00aa00aa00aa 7
    let b := transposeExchange a 0x0000cccc0000cccc 14
    transposeExchange b 0x00000000f0f0f0f0 28 =
      (1 : BitVec 64) <<< (8 * (i.val % 8) + i.val / 8) := by
  decide +kernel

/-- Decomposing an unsigned byte into two nonnegative signed operands
    preserves the exact product with an arbitrary signed activation. -/
theorem hq8_split_product (u : Fin 256) (x : Int) :
    (↑(u.val % 128) : Int) * x + 2 * (↑(64 * (u.val / 128) : Nat) * x) =
    (↑u.val : Int) * x := by
  rw [← Int.mul_assoc, ← Int.add_mul]
  congr 1
  omega

end LeanInfer.Proofs
