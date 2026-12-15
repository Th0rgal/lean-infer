import LeanInfer.Pack.SwizzleMath

/-!
# `LeanInfer.Contracts.Wave2` — Wave 2 contract extensions

`LeanInfer.Spec` is frozen; this module adds the Wave 2 contracts requested by review 164feffe.
Every contract is a plain `Prop` over the Float-free models in `LeanInfer.Pack.SwizzleMath`.
`StorageMapRoundTrip`, `TileStorageSwizzleEquiv`, `MultiSuperTileGemvEquiv`, `Group64RoundTrip` and
`SelfAdjoint` are parameterised by the implementation function they constrain (storage map, row
schedule, codec, transform); `LeanInfer.Proofs.Wave2Proofs` proves each for the real implementation
and refutes at least one mutant against the same statement. `ZeroPadInert` is a plain lemma-style
contract (no implementation parameter) about zero padding.

Errata for the frozen `LeanInfer.Spec` wording: scales are not "inline FP16" per element but one
IEEE binary16 scale per 64-weight group stored after the code planes of each super-tile, and the
Hadamard normalization is `1 / √(2^k)` applied to each side (a total `1 / 2^k`), not a single
`1 / 2^k` on one side.

Scope: integer codes and integer row scales. The `Float` reference evaluator, `Float` row scales,
the `1 / √(2^k)` normalization and the future Hexagon C leaf kernels are outside this model and are
listed in `TRUSTED.md`.
-/

namespace LeanInfer.Contracts

open LeanInfer.Pack

/-! ## 1. Super-tile storage order -/

/-- A storage map `idx : Fin 64 → Fin 64 → Fin 4096` is the row-major-by-group bijection:
    decoding a stored index gives back `(r, c)`, and every storage slot is hit by its own `(r, c)`. -/
def StorageMapRoundTrip (idx : Fin 64 → Fin 64 → Fin 4096) : Prop :=
  (∀ r c, storageRow (idx r c) = r ∧ storageCol (idx r c) = c) ∧
  (∀ i, idx (storageRow i) (storageCol i) = i)

/-- A storage map `idx` read by the HMX schedule computes the row-major scaled dot product over the
    **row-major-by-group** storage layout (`packed[64 r + c]`, one contiguous group per row, as
    `TileRef.groupPlaneOffset` lays out the bytes). The right-hand side fixes the layout literally, so
    a wrong storage map (e.g. column-major) is refutable against the same statement. -/
def TileStorageSwizzleEquiv (idx : Fin 64 → Fin 64 → Fin 4096) : Prop :=
  ∀ (packed : Fin 4096 → Int) (scale : Fin 64 → Int) (x : Fin 64 → Int) (r : Fin 64),
    hmxFourSubtileRowDot (fun row col => packed (idx row col)) scale x r =
      scale r * sumFin 64 (fun c => packed ⟨64 * r.val + c.val, by omega⟩ * x c)

/-! ## 2. Multi-super-tile GEMV -/

/-- A per-super-tile row schedule `rowDot`, summed over the `colTiles` column super-tiles of row
    block `rb`, equals the row-major reference GEMV for every matrix `[64 * rowTiles, 64 * colTiles]`,
    row block `rb` and in-tile row `r`. Parameterised by the schedule so a wrong schedule (e.g. one
    that reads the wrong vertical `32`-row half) is refutable. -/
def MultiSuperTileGemvEquiv
    (rowDot : (Fin 64 → Fin 64 → Int) → (Fin 64 → Int) → (Fin 64 → Int) → Fin 64 → Int) : Prop :=
  ∀ (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64),
    sumFin colTiles (fun cg => rowDot (level rb cg) (scale rb cg) (x cg) r) =
      multiSuperTileGemvRef colTiles level scale x rb r

/-- Zero padding is inert: if every padded weight column `c ≥ cols` is zero, the padded row dot
    product over `64 * colTiles` columns equals the dot product over the true `cols` columns,
    whatever the padded activations are. This is the contract behind `padTo64` / `padMatrix`. -/
def ZeroPadInert (colTiles cols : Nat) (w x : Fin (64 * colTiles) → Int) : Prop :=
  (∀ c : Fin (64 * colTiles), cols ≤ c.val → w c = 0) →
  sumFin (64 * colTiles) (fun c => w c * x c) =
    sumFin (64 * colTiles) (fun c => if c.val < cols then w c * x c else 0)

/-! ## 3. Group-64 codec round trips -/

/-- `unpack ∘ pack` is the identity on every group of 64 codes below `2^bits`. -/
def Group64RoundTrip {n : Nat} (bits : Nat)
    (pack : (Fin 64 → Nat) → Fin n → Nat)
    (unpack : (Fin n → Nat) → Fin 64 → Nat) : Prop :=
  ∀ codes : Fin 64 → Nat, (∀ i, codes i < 2 ^ bits) → ∀ i, unpack (pack codes) i = codes i

/-- `HQ4` nibble codec round trip (32 bytes per group). -/
def Hq4RoundTrip : Prop := Group64RoundTrip 4 packHq4Group64 unpackHq4Group64

/-- `HQ2_HAD` 2-plane codec round trip (16 bytes per group). -/
def Hq2RoundTrip : Prop := Group64RoundTrip 2 packHq2Group64 unpackHq2Group64

/-- `HQ3_HAD` 3-plane codec round trip (24 bytes per group). -/
def Hq3RoundTrip : Prop := Group64RoundTrip 3 packHq3Group64 unpackHq3Group64

/-! ## 4. Walsh-Hadamard symmetry -/

/-- A transform is self-adjoint for `HVec.dot`: `dot q (t x) = dot (t q) x`.
    For the FWHT this lets the rotation move from the weights to the activations. -/
def SelfAdjoint (t : {k : Nat} → HVec k → HVec k) : Prop :=
  ∀ (k : Nat) (q x : HVec k), HVec.dot q (t x) = HVec.dot (t q) x

/-- The unnormalized integer FWHT is self-adjoint. -/
def FwhtSelfAdjoint : Prop := SelfAdjoint HVec.fwht

/-! ## 5. Single-coordinate residual quadratic-form update -/

/-- A single-coordinate `O(n)` delta evaluator `delta` computes the exact change in the residual
    quadratic form `(v - q')ᵀ H (v - q') - (v - q)ᵀ H (v - q)` for every symmetric matrix `H`,
    target vector `v`, reconstruction vector `q`, coordinate `i` and candidate reconstruction `qi'`.
    Parameterised by `delta` so substituting the reconstruction `qi'` instead of the residual
    `vᵢ - qi'` is refutable against the same statement. -/
def CoordQuadDeltaExact
    (delta : {n : Nat} → (Fin n → Fin n → Int) → (Fin n → Int) → (Fin n → Int) → Fin n → Int → Int) : Prop :=
  ∀ (n : Nat) (H : Fin n → Fin n → Int),
    (∀ a b, H a b = H b a) →
    ∀ (v q : Fin n → Int) (i : Fin n) (qi' : Int),
      let d : Fin n → Int := fun j => v j - q j
      let d' : Fin n → Int := fun j => v j - setCoord q i qi' j
      quadForm n H d' - quadForm n H d = delta H v q i qi'

end LeanInfer.Contracts
