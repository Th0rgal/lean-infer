import LeanInfer.Pack.SwizzleMath

/-!
# `LeanInfer.Contracts.Wave2` — Wave 2 contract extensions

`LeanInfer.Spec` is frozen; this module adds the Wave 2 contracts requested by review 164feffe.
Every contract is a plain `Prop` over the Float-free models in `LeanInfer.Pack.SwizzleMath`.
Contracts are parameterised by the implementation function they constrain (storage map, codec,
transform), so a mutant implementation can be refuted against the same statement.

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

/-- The HMX schedule reading the packed super-tile through `storageIdx` computes the row-major
    scaled dot product of row `r` of that storage. -/
def TileStorageSwizzleEquiv
    (packed : Fin 4096 → Int) (scale : Fin 64 → Int) (x : Fin 64 → Int) (r : Fin 64) : Prop :=
  hmxStorageRowDot packed scale x r =
    scale r * sumFin 64 (fun c => packed ⟨64 * r.val + c.val, by omega⟩ * x c)

/-! ## 2. Multi-super-tile GEMV -/

/-- For every `[64 * rowTiles, 64 * colTiles]` matrix, the HMX-scheduled GEMV equals the row-major
    reference at every row-block `rb` and in-tile row `r`. -/
def MultiSuperTileGemvEquiv
    (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64) : Prop :=
  multiSuperTileGemvHmx colTiles level scale x rb r =
    multiSuperTileGemvRef colTiles level scale x rb r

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

end LeanInfer.Contracts
