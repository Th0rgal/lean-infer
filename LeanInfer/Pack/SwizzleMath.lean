/-!
# `LeanInfer.Pack.SwizzleMath` — Pure Mathematical Models for HMX 4-Tile Swizzling, Bit-Plane Packing & FWHT

Provides total, `Float`-free mathematical definitions (`Nat` / `Int` / `Fin` / binary Hadamard tree `HVec`)
used by `LeanInfer.Spec` and `LeanInferProofs` (`0 import Lean`, `0 sorryAx`, `0 native_decide`):

1. **Group-64 Bit-Plane & Nibble Codec (`HQ4` 4-bit nibbles, `HQ3_HAD` 3-plane LSB, `HQ2_HAD` 2-plane LSB)**:
   Intended to match the byte/bit layout of `LeanInfer/Cpu/TileRef.lean` (`packGroup64` / `unpackGroup64`).
   That correspondence is checked by the executable differential test `LeanInfer.Cpu.testCodecDifferential`
   (`linfer-cpu-test`), not by a kernel proof; the Hexagon C leaf kernels do not exist yet (only
   prototypes in `c/linfer_abi.h`). Both gaps are listed in `TRUSTED.md`.
2. **HMX `64 x 64` Super-Tile vs `2 x 2` (`4 x 32x32`) Crouton Sub-Tile + Depth-4 K-Chunk Accumulation**:
   Models row-major `64 x 64` scaled integer dot product vs decomposing each super-tile into 4 `32 x 32`
   HMX tiles (`(qr, qc) ∈ {0, 1} x {0, 1}`), each accumulated across `8` K-chunks of `4` MACs (`32 = 8 x 4`).
3. **Exact Integer Walsh-Hadamard Transform (`HVec k`, dimension `2^k` for arbitrary `k : Nat`)**:
   Recursive `(u + v, u - v)` butterfly tree supporting universally quantified proofs of `H(H v) = 2^k v`
   and inner-product invariance `⟨H w, H x⟩ = 2^k ⟨w, x⟩` across all power-of-two dimensions (`32, 64, 128, 512, 2048, ...`).
-/

namespace LeanInfer.Pack

/-- Exact power of two as an `Int` (`pow2 0 = 1`, `pow2 (k + 1) = 2 * pow2 k`), matching the
    unnormalized FWHT scale factor `2^k` without importing `Nat` casts into the contracts. -/
def pow2 : Nat → Int
  | 0     => 1
  | k + 1 => 2 * pow2 k

/-! ## 1. Finite summation over `Fin n` -/

/-- Exact integer sum `∑_{i < n} f i` over `Fin n`. -/
def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-! ## 2. Group-64 Nibble (`HQ4`) & Multi-Bit-Plane (`HQ2_HAD`, `HQ3_HAD`) Pure Codec -/

/-- Pack two 4-bit unsigned codes (`lo` at even index `2*i`, `hi` at odd index `2*i + 1`) into one byte. -/
def packNibbleByte (lo hi : Nat) : Nat :=
  (lo % 16) + 16 * (hi % 16)

/-- Unpack code `idx < 64` from 32 nibble-packed bytes (`HQ4` layout). -/
def unpackHq4Group64 (bytes32 : Fin 32 → Nat) (idx : Fin 64) : Nat :=
  let b := bytes32 ⟨idx.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
  if idx.val % 2 == 0 then b % 16 else (b / 16) % 16

/-- Pack 64 4-bit codes into 32 bytes (`HQ4` layout). -/
def packHq4Group64 (codes : Fin 64 → Nat) : Fin 32 → Nat :=
  fun i =>
    let lo := codes ⟨2 * i.val, by omega⟩
    let hi := codes ⟨2 * i.val + 1, by omega⟩
    packNibbleByte lo hi

/-- Pack 8 1-bit plane entries (`bit_0 .. bit_7 ∈ {0, 1}`) into one byte `∑_{j < 8} bit_j * 2^j`. -/
def packBitByte8 (bits8 : Fin 8 → Nat) : Nat :=
  (bits8 ⟨0, by decide⟩ % 2) +
  2 * (bits8 ⟨1, by decide⟩ % 2) +
  4 * (bits8 ⟨2, by decide⟩ % 2) +
  8 * (bits8 ⟨3, by decide⟩ % 2) +
  16 * (bits8 ⟨4, by decide⟩ % 2) +
  32 * (bits8 ⟨5, by decide⟩ % 2) +
  64 * (bits8 ⟨6, by decide⟩ % 2) +
  128 * (bits8 ⟨7, by decide⟩ % 2)

/-- Extract bit `j < 8` from a packed plane byte. -/
def unpackBitByte8 (byte : Nat) (j : Fin 8) : Nat :=
  (byte / (2 ^ j.val)) % 2

/-- Pack 64 2-bit codes (`HQ2_HAD`, `0..3`) into `2 x 8 = 16` plane bytes
    (plane `p ∈ {0, 1}`, byte `b ∈ 0..7`, bit `j ∈ 0..7` = bit `p` of code `8*b + j`). -/
def packHq2Group64 (codes : Fin 64 → Nat) : Fin 16 → Nat :=
  fun idx =>
    let p := idx.val / 8
    let b := idx.val % 8
    packBitByte8 fun j => (codes ⟨8 * b + j.val, by omega⟩ / (2 ^ p)) % 2

/-- Unpack code `i < 64` from 16 `HQ2_HAD` bit-plane bytes. -/
def unpackHq2Group64 (bytes16 : Fin 16 → Nat) (i : Fin 64) : Nat :=
  let b := i.val / 8
  let j : Fin 8 := ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
  let bit0 := unpackBitByte8 (bytes16 ⟨b, by omega⟩) j
  let bit1 := unpackBitByte8 (bytes16 ⟨8 + b, by omega⟩) j
  bit0 + 2 * bit1

/-- Pack 64 3-bit codes (`HQ3_HAD`, `0..7`) into `3 x 8 = 24` plane bytes
    (plane `p ∈ {0, 1, 2}`, byte `b ∈ 0..7`, bit `j ∈ 0..7` = bit `p` of code `8*b + j`). -/
def packHq3Group64 (codes : Fin 64 → Nat) : Fin 24 → Nat :=
  fun idx =>
    let p := idx.val / 8
    let b := idx.val % 8
    packBitByte8 fun j => (codes ⟨8 * b + j.val, by omega⟩ / (2 ^ p)) % 2

/-- Unpack code `i < 64` from 24 `HQ3_HAD` bit-plane bytes. -/
def unpackHq3Group64 (bytes24 : Fin 24 → Nat) (i : Fin 64) : Nat :=
  let b := i.val / 8
  let j : Fin 8 := ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
  let bit0 := unpackBitByte8 (bytes24 ⟨b, by omega⟩) j
  let bit1 := unpackBitByte8 (bytes24 ⟨8 + b, by omega⟩) j
  let bit2 := unpackBitByte8 (bytes24 ⟨16 + b, by omega⟩) j
  bit0 + 2 * bit1 + 4 * bit2

/-! ## 3. HMX `64 x 64` Super-Tile vs `2 x 2` (`4 x 32x32`) Crouton Sub-Tile Accumulation -/

/-- Mathematical row-major dot product for row `r < 64` of a `64 x 64` super-tile:
    `scale[r] * ∑_{c < 64} level[r, c] * x[c]`. -/
def superTileRowDot
    (level : Fin 64 → Fin 64 → Int)
    (scale : Fin 64 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  scale r * sumFin 64 (fun c => level r c * x c)

/-- One `32 x 32` HMX crouton sub-tile `(qr, qc) ∈ Fin 2 x Fin 2` accumulated in hardware depth-4
    K-chunks (`8` chunks x `4` MACs = `32` K-columns) for local row `lr : Fin 32`. -/
def hmxSubtile32x32CroutonRow
    (level : Fin 64 → Fin 64 → Int)
    (x : Fin 64 → Int)
    (qr qc : Fin 2)
    (lr : Fin 32) : Int :=
  let globalRow : Fin 64 := ⟨32 * qr.val + lr.val, by omega⟩
  sumFin 8 fun kChunk =>
    sumFin 4 fun kInner =>
      let globalCol : Fin 64 := ⟨32 * qc.val + (4 * kChunk.val + kInner.val), by omega⟩
      level globalRow globalCol * x globalCol

/-- Complete HMX `2 x 2` (`4 x 32x32`) sub-tile schedule for row `r : Fin 64`:
    selects vertical tile half `qr = r / 32` and local tile row `lr = r % 32`, accumulates the left
    `32 x 32` crouton (`qc = 0`) and right `32 x 32` crouton (`qc = 1`) with inline row scale `scale[r]`. -/
def hmxFourSubtileRowDot
    (level : Fin 64 → Fin 64 → Int)
    (scale : Fin 64 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  let qr : Fin 2 := ⟨r.val / 32, by omega⟩
  let lr : Fin 32 := ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩
  let left32  := hmxSubtile32x32CroutonRow level x qr ⟨0, by decide⟩ lr
  let right32 := hmxSubtile32x32CroutonRow level x qr ⟨1, by decide⟩ lr
  scale r * left32 + scale r * right32

/-! ### Super-tile storage order

A `64 x 64` super-tile holds its codes **row-major by group**: code `(r, c)` lives at storage index
`64 r + c` (row `r` is one contiguous group of 64 codes, exactly as `TileRef.groupPlaneOffset`
places group `r` at `r * groupBytes`). The HMX schedule reads the packed buffer through this map. -/

/-- Storage index of code `(r, c)` inside one super-tile. -/
def storageIdx (r c : Fin 64) : Fin 4096 := ⟨64 * r.val + c.val, by omega⟩

/-- Row of storage index `i`. -/
def storageRow (i : Fin 4096) : Fin 64 := ⟨i.val / 64, by omega⟩

/-- Column of storage index `i`. -/
def storageCol (i : Fin 4096) : Fin 64 := ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩

/-- HMX crouton schedule reading codes straight from the packed super-tile storage. -/
def hmxStorageRowDot
    (packed : Fin 4096 → Int)
    (scale : Fin 64 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  hmxFourSubtileRowDot (fun row col => packed (storageIdx row col)) scale x r

/-- Multi-super-tile `[64 * rowTiles, 64 * colTiles]` row-major reference GEMV at `(rb, rInTile)`. -/
def multiSuperTileGemvRef
    (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64) : Int :=
  sumFin colTiles (fun cg => superTileRowDot (level rb cg) (scale rb cg) (x cg) r)

/-- Multi-super-tile `[64 * rowTiles, 64 * colTiles]` HMX `4 x 32x32` crouton-scheduled GEMV. -/
def multiSuperTileGemvHmx
    (colTiles : Nat)
    (level : Nat → Fin colTiles → Fin 64 → Fin 64 → Int)
    (scale : Nat → Fin colTiles → Fin 64 → Int)
    (x : Fin colTiles → Fin 64 → Int)
    (rb : Nat) (r : Fin 64) : Int :=
  sumFin colTiles (fun cg => hmxFourSubtileRowDot (level rb cg) (scale rb cg) (x cg) r)

/-! ## 4. Exact Integer Walsh-Hadamard Transform (`HVec k`, dimension `2^k` for all `k : Nat`) -/

/-- Exact length-`2^k` integer vector represented as a complete binary butterfly tree. -/
inductive HVec : Nat → Type where
  | scalar : Int → HVec 0
  | node   : {k : Nat} → HVec k → HVec k → HVec (k + 1)
  deriving Repr, DecidableEq

namespace HVec

def toList : {k : Nat} → HVec k → List Int
  | 0, .scalar v => [v]
  | _ + 1, .node lo hi => lo.toList ++ hi.toList

def add : {k : Nat} → HVec k → HVec k → HVec k
  | 0, .scalar a, .scalar b => .scalar (a + b)
  | _ + 1, .node a0 a1, .node b0 b1 => .node (add a0 b0) (add a1 b1)

def sub : {k : Nat} → HVec k → HVec k → HVec k
  | 0, .scalar a, .scalar b => .scalar (a - b)
  | _ + 1, .node a0 a1, .node b0 b1 => .node (sub a0 b0) (sub a1 b1)

def scale (s : Int) : {k : Nat} → HVec k → HVec k
  | 0, .scalar a => .scalar (s * a)
  | _ + 1, .node lo hi => .node (scale s lo) (scale s hi)

def dot : {k : Nat} → HVec k → HVec k → Int
  | 0, .scalar a, .scalar b => a * b
  | _ + 1, .node a0 a1, .node b0 b1 => dot a0 b0 + dot a1 b1

/-- Unnormalized integer Fast Walsh-Hadamard Transform (`H_0 = [1]`, `H_{k+1} = [[H_k, H_k], [H_k, -H_k]]`).
    The `Float` reference `LeanInfer.Cpu.fwhtStage` / `fwhtNormalized?` (`LeanInfer/Cpu/RefEval.lean`)
    applies the same `(u + v, u - v)` butterflies and then scales by `1 / √(2^k)`; that link (and Float
    rounding) is outside this model and is listed in `TRUSTED.md`. -/
def fwht : {k : Nat} → HVec k → HVec k
  | 0, .scalar a => .scalar a
  | _ + 1, .node lo hi =>
    let flo := fwht lo
    let fhi := fwht hi
    .node (add flo fhi) (sub flo fhi)

end HVec

/-! ## 5. Symmetric quadratic-form residual coordinate update (`Packer.refineCodesDense`) -/

/-- Exact integer quadratic form `dᵀ H d = ∑_{a < n} d[a] * (∑_{b < n} H[a, b] * d[b])`. -/
def quadForm (n : Nat) (H : Fin n → Fin n → Int) (d : Fin n → Int) : Int :=
  sumFin n (fun a => d a * sumFin n (fun b => H a b * d b))

/-- Functional update of coordinate `i` of `x` to `val`. -/
def setCoord {n : Nat} (x : Fin n → Int) (i : Fin n) (val : Int) : Fin n → Int :=
  fun j => if j = i then val else x j

/-- `O(n)` single-coordinate increment of `(v - q)ᵀ H (v - q)` when reconstruction `q[i]` is
    replaced by candidate reconstruction `qi'` (`s · level(u)`), i.e. residual `dᵢ = vᵢ - qᵢ`
    moves to `c = vᵢ - qi'`. -/
def coordResidualDelta {n : Nat} (H : Fin n → Fin n → Int) (v q : Fin n → Int)
    (i : Fin n) (qi' : Int) : Int :=
  let d : Fin n → Int := fun j => v j - q j
  let di := d i
  let c := v i - qi'
  let cross := sumFin n (fun j => if j = i then 0 else H i j * d j)
  (c - di) * ((c + di) * H i i + 2 * cross)

end LeanInfer.Pack
