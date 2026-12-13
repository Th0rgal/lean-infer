import LeanInfer.IR.BlockGraph
import LeanInfer.Cpu.RefEval

/-!
# CPU reference for Hexagon HMX 4-tile super-tiles (`64 x 64` = `4 x 32x32`)

Pure-Lean executable oracle and Wave 2 `.linfer` binary byte-layout reference for the clean-slate
tiled weight formats:

* `HQ4`     — 4-bit signed grid `[-8, 7]`, per-group-64 FP16 scale, nibble-packed (`2176 B` / super-tile).
* `HQ3_HAD` — 3-bit signed grid `[-4, 3]`, per-group-64 FP16 scale, 3 bit-planes per group,
              Walsh-Hadamard rotation of the input dimension (`1664 B` / super-tile).
* `HQ2_HAD` — 2-bit uniform mid-riser grid `{-1.5, -0.5, 0.5, 1.5}`, per-group-64 FP16 scale,
              2 bit-planes per group, Walsh-Hadamard rotation (`1152 B` / super-tile).
* `HQ_PAGE` — 4096 B Engram flash page: `60` rows x `128`-dim 4-bit `64 B` payload slots (`[0, 3840)`),
              `60 x 2` FP16 group-64 scales (`[3840, 4080)`), 16 B header + CRC32 (`[4080, 4096)`).

Super-tile geometry (`BlockGraph.lean` canonical Wave 2 `.linfer` layout):
- `64` rows x `64` cols (`2 x 2` grid of `32x32` HMX tiles = `4096` weights).
- Each row of a super-tile is one contiguous 64-weight K-group (`64` groups per super-tile).
- Within each `superTileBytes` (`2176 / 1664 / 1152 B`) record on disk / in VTCM:
  * `[0, superTilePlaneBytes)`: `64` packed groups (`2048 / 1536 / 1024 B`, 128-byte aligned),
  * `[superTilePlaneBytes, superTileBytes)`: `64` little-endian IEEE-754 binary16 scales (`128 B`,
    one exact 1024-bit HVX vector).
- Most `Qwen4-35B-A3B` 2D projection dimensions (`64, 128, 256, 512, 2048, 4096, 8192, 12288, 248320`)
  are exact multiples of `64`; the HC bridge `hc_down_inject [8192, 260]` is not and is zero-padded
  to `[8192, 320]` by `LeanInfer.Packer.padMatrix` (`QuantFormat.tiledBytes` uses `padTo64`).
-/

namespace LeanInfer.Cpu

open LeanInfer.IR

/-! ## Small numeric helpers -/

/-- Inner product over the common prefix. -/
def dotRef (a b : Array Float) : Float := Id.run do
  let mut acc := 0.0
  for i in [0:min a.size b.size] do
    acc := acc + a[i]! * b[i]!
  return acc

/-- Cosine similarity (`0` if either vector is zero). -/
def cosineSim (a b : Array Float) : Float :=
  let na := Float.sqrt (dotRef a a)
  let nb := Float.sqrt (dotRef b b)
  if na == 0.0 || nb == 0.0 then 0.0 else dotRef a b / (na * nb)

/-- `‖a - b‖_∞` (`inf` on size mismatch). -/
def maxAbsDiff (a b : Array Float) : Float :=
  if a.size != b.size then
    1.0 / 0.0
  else Id.run do
    let mut m := 0.0
    for i in [0:a.size] do
      let d := Float.abs (a[i]! - b[i]!)
      if d > m then m := d
    return m

/-- Apply `fwhtNormalized?` independently to every contiguous `block`-sized chunk.
    Fails closed if `block` is not a power of two or does not divide `xs.size`. -/
def fwhtBlocks? (xs : Array Float) (block : Nat) : Option (Array Float) :=
  if !ModelArchSpec.isPowerOfTwo block || xs.size % block != 0 then
    none
  else Id.run do
    let mut out : Array Float := Array.mkEmpty xs.size
    for b in [0:xs.size / block] do
      match fwhtNormalized? (xs.extract (b * block) (b * block + block)) with
      | some ys => out := out ++ ys
      | none => return none
    return some out

/-! ## IEEE-754 binary16 scale codec -/

/-- Round-to-nearest encode of a finite `Float` to IEEE binary16 bits (saturates finite overflow at `±65504`,
    preserves NaN as `0x7E00`). -/
def fp16Bits (x : Float) : UInt16 :=
  if x != x then
    0x7E00
  else
    let sign : UInt16 := if x < 0.0 then 0x8000 else 0
    let a := Float.abs x
    if a == 0.0 then
      sign
    else if a >= 65504.0 then
      sign ||| 0x7BFF
    else
      let (_, e) := a.frExp          -- a = m * 2^e, m ∈ [0.5, 1)
      let ex := e - 1                -- a = 1.f * 2^ex
      if ex < -14 then
        let mant := (Float.scaleB a 24).round
        sign ||| mant.toUInt16
      else
        let frac := (Float.scaleB a (-ex) - 1.0) * 1024.0
        let mant := frac.round.toUInt64.toNat
        let (ex', mant') := if mant ≥ 1024 then (ex + 1, 0) else (ex, mant)
        if ex' > 15 then
          sign ||| 0x7BFF
        else
          let biased := (ex' + 15).toNat
          sign ||| (UInt16.ofNat biased <<< 10) ||| UInt16.ofNat mant'

/-- Full IEEE-754 binary16 decode (including subnormals, `±Inf`, and `NaN`). -/
def fp16ToFloat (h : UInt16) : Float :=
  let sign := if h &&& 0x8000 != 0 then -1.0 else 1.0
  let ex := ((h >>> 10) &&& 0x1F).toNat
  let mantBits := (h &&& 0x3FF).toNat
  let mant := Float.ofNat mantBits
  if ex == 0 then
    sign * Float.scaleB mant (-24)
  else if ex == 31 then
    if mantBits == 0 then sign * (1.0 / 0.0) else 0.0 / 0.0
  else
    sign * Float.scaleB (1.0 + mant / 1024.0) ((ex : Int) - 15)

/-- Round a scale through IEEE binary16. -/
def fp16Round (x : Float) : Float := fp16ToFloat (fp16Bits x)

/-! ## Little-endian byte helpers -/

def putU16LE (b : ByteArray) (off : Nat) (v : UInt16) : ByteArray :=
  (b.set! off v.toUInt8).set! (off + 1) (v >>> 8).toUInt8

def getU16LE (b : ByteArray) (off : Nat) : UInt16 :=
  (b.get! off).toUInt16 ||| ((b.get! (off + 1)).toUInt16 <<< 8)

def putU32LE (b : ByteArray) (off : Nat) (v : UInt32) : ByteArray :=
  let b := putU16LE b off v.toUInt16
  putU16LE b (off + 2) (v >>> 16).toUInt16

def getU32LE (b : ByteArray) (off : Nat) : UInt32 :=
  (getU16LE b off).toUInt32 ||| ((getU16LE b (off + 2)).toUInt32 <<< 16)

/-! ## Generic uniform-grid group quantizer -/

/-- Uniform reconstruction grid `level(u) = u + offset`, `u ∈ [0, levels)`. -/
structure QuantGrid where
  levels    : Nat
  offset    : Float
  /-- Symmetric grids are sign-invariant, so negative scales need not be searched. -/
  symmetric : Bool
  deriving Repr, Inhabited

namespace QuantGrid

def level (g : QuantGrid) (u : Nat) : Float := Float.ofNat u + g.offset

/-- Nearest code for `v` under scale `s` (zero scale encodes the level closest to `0`). -/
def encode (g : QuantGrid) (s v : Float) : Nat :=
  let maxU := Float.ofNat (g.levels - 1)
  let t := if s == 0.0 then -g.offset else v / s - g.offset
  let r := t.round
  let c := if r < 0.0 then 0.0 else if r > maxU then maxU else r
  c.toUInt64.toNat

def codesFor (g : QuantGrid) (vs : Array Float) (s : Float) : Array Nat :=
  vs.map (g.encode s)

def sse (g : QuantGrid) (vs : Array Float) (s : Float) (codes : Array Nat) : Float := Id.run do
  let mut acc := 0.0
  for i in [0:vs.size] do
    let d := vs[i]! - s * g.level codes[i]!
    acc := acc + d * d
  return acc

/-- MSE-optimal (grid-searched + least-squares refined) signed group scale, rounded via `roundScale`
    (default `fp16Round`) before code assignment so packed FP16 scales reproduce exact dequantization. -/
def quantizeGroup (g : QuantGrid) (vs : Array Float)
    (roundScale : Float → Float := fp16Round) : Float × Array Nat :=
  let amax := vs.foldl (fun m v => max m (Float.abs v)) 0.0
  if amax == 0.0 then
    (0.0, g.codesFor vs 0.0)
  else Id.run do
    let maxPos := g.level (g.levels - 1)
    let base := amax / maxPos
    let signs : List Float := if g.symmetric then [1.0] else [1.0, -1.0]
    let s0 := roundScale base
    let c0 := g.codesFor vs s0
    let mut best := (s0, c0)
    let mut bestErr := g.sse vs s0 c0
    for sgn in signs do
      for k in [0:33] do
        let ratio := 0.5 + 0.025 * Float.ofNat k
        let s := roundScale (sgn * base * ratio)
        let codes := g.codesFor vs s
        let err := g.sse vs s codes
        if err < bestErr then
          best := (s, codes); bestErr := err
        let mut num := 0.0
        let mut den := 0.0
        for i in [0:vs.size] do
          let l := g.level codes[i]!
          num := num + vs[i]! * l
          den := den + l * l
        if den > 0.0 then
          let s2 := roundScale (num / den)
          let codes2 := g.codesFor vs s2
          let err2 := g.sse vs s2 codes2
          if err2 < bestErr then
            best := (s2, codes2); bestErr := err2
    return best

end QuantGrid

/-! ## `64 x 64` 4-tile HMX super-tile formats (`BlockGraph.lean` canonical layout) -/

def superTileRows : Nat := 64
def superTileCols : Nat := 64
def superTileGroupSize : Nat := 64
def superTileGroups : Nat := 64
def superTileScaleBytes : Nat := 128  -- 64 x 2 B IEEE binary16 scales

/-- Reference HMX super-tile weight formats. -/
inductive TileFmt where
  | hq4
  | hq8
  | hq3Had
  | hq2Had
  deriving Repr, DecidableEq, Inhabited, BEq

namespace TileFmt

def name : TileFmt → String
  | .hq4 => "HQ4"
  | .hq8 => "HQ8"
  | .hq3Had => "HQ3_HAD"
  | .hq2Had => "HQ2_HAD"

def bits : TileFmt → Nat
  | .hq4 => 4
  | .hq8 => 8
  | .hq3Had => 3
  | .hq2Had => 2

def grid : TileFmt → QuantGrid
  | .hq4    => { levels := 16,  offset := -8.0,  symmetric := false }  -- [-8, 7]
  | .hq8    => { levels := 256, offset := -128.0, symmetric := false } -- [-128, 127]
  | .hq3Had => { levels := 8,  offset := -4.0,  symmetric := false }  -- [-4, 3]
  | .hq2Had => { levels := 4,  offset := -1.5,  symmetric := true }   -- {±0.5, ±1.5}

def rotated : TileFmt → Bool
  | .hq4 => false
  | .hq8 => false
  | _ => true

/-- Packed code bytes of one 64-weight group (`32 / 24 / 16 B`). -/
def groupBytes (f : TileFmt) : Nat := 8 * f.bits

/-- Packed code bytes of one `64 x 64` super-tile (`64` groups = `2048 / 1536 / 1024 B`). -/
def superTilePlaneBytes (f : TileFmt) : Nat := superTileGroups * f.groupBytes

/-- Complete on-disk byte size of one `64 x 64` super-tile (`planes + 128 B` of IEEE binary16 group-64 scales = `2176 / 1664 / 1152 B`). -/
def superTileTotalBytes (f : TileFmt) : Nat := f.superTilePlaneBytes + superTileScaleBytes

def toQuantFormat : TileFmt → QuantFormat
  | .hq4 => .hq4Tile
  | .hq8 => .hq8Tile
  | .hq3Had => .hq3Had
  | .hq2Had => .hq2Had

end TileFmt

/-- Pack 64 codes: nibbles (`HQ4`, low nibble = even index, 32 B) or `bits` LSB-first bit-planes
    of 8 bytes each (`HQ3_HAD` = 24 B, `HQ2_HAD` = 16 B; plane `p` byte `b` bit `j` = bit `p` of code `8b + j`). -/
def packGroup64 (fmt : TileFmt) (codes : Array Nat) : Array UInt8 :=
  match fmt with
  | .hq4 =>
    Array.ofFn (n := 32) fun i =>
      UInt8.ofNat ((codes[2 * i.val]! % 16) + 16 * (codes[2 * i.val + 1]! % 16))
  | _ =>
    Array.ofFn (n := fmt.groupBytes) fun idx =>
      let p := idx.val / 8
      let b := idx.val % 8
      UInt8.ofNat <| (List.range 8).foldl
        (fun acc j => acc + (((codes[8 * b + j]! >>> p) % 2) <<< j)) 0

/-- Inverse of `packGroup64` reading `fmt.groupBytes` bytes at `base`. -/
def unpackGroup64 (fmt : TileFmt) (bytes : ByteArray) (base : Nat) : Array Nat :=
  match fmt with
  | .hq4 =>
    Array.ofFn (n := 64) fun i =>
      let byte := (bytes.get! (base + i.val / 2)).toNat
      if i.val % 2 == 0 then byte % 16 else byte / 16
  | _ =>
    Array.ofFn (n := 64) fun i =>
      let b := i.val / 8
      let j := i.val % 8
      (List.range fmt.bits).foldl
        (fun acc p => acc + ((((bytes.get! (base + 8 * p + b)).toNat >>> j) % 2) <<< p)) 0

/-- Self-contained on-disk / VTCM packed `[rows, cols]` matrix as a row-major grid of `64 x 64` super-tiles.
    `bytes` stores BOTH bit-planes AND inline little-endian IEEE-754 binary16 scales (`128 B` per super-tile),
    matching `QuantFormat.tiledBytes` (`BlockGraph.lean`) byte-for-byte with zero out-of-band arrays. -/
structure PackedTile where
  fmt      : TileFmt
  rows     : Nat
  cols     : Nat
  hadBlock : Nat
  bytes    : ByteArray

namespace PackedTile

def colSuperTiles (t : PackedTile) : Nat := t.cols / superTileCols

def numSuperTiles (t : PackedTile) : Nat := (t.rows / superTileRows) * t.colSuperTiles

/-- Base byte offset of super-tile `(r / 64, cg)` in `bytes`. -/
def superTileBase (fmt : TileFmt) (cols r cg : Nat) : Nat :=
  ((r / superTileRows) * (cols / superTileCols) + cg) * fmt.superTileTotalBytes

/-- Byte offset of packed codes for 64-weight group `(r, cg)`. -/
def groupPlaneOffset (fmt : TileFmt) (cols r cg : Nat) : Nat :=
  superTileBase fmt cols r cg + (r % superTileRows) * fmt.groupBytes

/-- Byte offset of the 2-byte inline IEEE binary16 scale for group `(r, cg)`. -/
def groupScaleOffset (fmt : TileFmt) (cols r cg : Nat) : Nat :=
  superTileBase fmt cols r cg + fmt.superTilePlaneBytes + (r % superTileRows) * 2

def codesAt (t : PackedTile) (r cg : Nat) : Array Nat :=
  unpackGroup64 t.fmt t.bytes (groupPlaneOffset t.fmt t.cols r cg)

def scaleBitsAt (t : PackedTile) (r cg : Nat) : UInt16 :=
  getU16LE t.bytes (groupScaleOffset t.fmt t.cols r cg)

def scaleAt (t : PackedTile) (r cg : Nat) : Float :=
  fp16ToFloat (t.scaleBitsAt r cg)

/-- All codes in row-major `[rows, cols]` order. -/
def unpackCodes (t : PackedTile) : Array Nat := Id.run do
  let mut out : Array Nat := Array.mkEmpty (t.rows * t.cols)
  for r in [0:t.rows] do
    for cg in [0:t.colSuperTiles] do
      out := out ++ t.codesAt r cg
  return out

/-- Dequantized weights in the stored (rotated, if `fmt.rotated`) domain. -/
def dequantize (t : PackedTile) : Array Float := Id.run do
  let g := t.fmt.grid
  let mut out : Array Float := Array.mkEmpty (t.rows * t.cols)
  for r in [0:t.rows] do
    for cg in [0:t.colSuperTiles] do
      let s := t.scaleAt r cg
      out := out ++ (t.codesAt r cg).map (fun u => s * g.level u)
  return out

/-- Whether a `PackedTile` applies block Walsh-Hadamard rotation (`HQ2_HAD`/`HQ3_HAD` always,
    or `HQ4` when packed with `hadBlock ≥ 64`). -/
def isRotated (t : PackedTile) : Bool :=
  t.fmt.rotated || (t.fmt == .hq4 && t.hadBlock > 0)

/-- Dequantized weights mapped back to the original domain (`W ≈ Wq H`, since `H H = I`). -/
def dequantizeOriginal? (t : PackedTile) : Option (Array Float) :=
  if t.isRotated then fwhtBlocks? t.dequantize t.hadBlock else some t.dequantize

end PackedTile

/-- Valid super-tiled shape: non-empty, `rows % 64 = 0`, `cols % 64 = 0`. -/
def superTileShapeOk (rows cols : Nat) : Bool :=
  rows > 0 && cols > 0 && rows % superTileRows == 0 && cols % superTileCols == 0

/-- Quantize + pack a row-major `[rows, cols]` matrix into self-contained `64 x 64` super-tile bytes
    with IEEE binary16 group-64 scales (`128 B` per super-tile). -/
def quantizeTile? (fmt : TileFmt) (w : Array Float) (rows cols : Nat)
    (hadBlock : Nat := if fmt.rotated then 64 else 0) : Option PackedTile := do
  if !superTileShapeOk rows cols || w.size != rows * cols then none
  let useHad := fmt.rotated || (fmt == .hq4 && hadBlock > 0)
  if useHad && (hadBlock < 64 || cols % hadBlock != 0 || !ModelArchSpec.isPowerOfTwo hadBlock) then none
  if !useHad && hadBlock != 0 then none
  let wr ← if useHad then fwhtBlocks? w hadBlock else some w
  let g := fmt.grid
  let colGroups := cols / superTileCols
  let totalBytes := (rows / superTileRows) * colGroups * fmt.superTileTotalBytes
  let bytes := Id.run do
    let mut buf := ByteArray.mk (Array.replicate totalBytes (0 : UInt8))
    for r in [0:rows] do
      for cg in [0:colGroups] do
        let start := r * cols + cg * superTileGroupSize
        let (s, codes) := g.quantizeGroup (wr.extract start (start + superTileGroupSize)) fp16Round
        let planeOff := PackedTile.groupPlaneOffset fmt cols r cg
        let pBytes := packGroup64 fmt codes
        for i in [0:pBytes.size] do
          buf := buf.set! (planeOff + i) pBytes[i]!
        let scaleOff := PackedTile.groupScaleOffset fmt cols r cg
        buf := putU16LE buf scaleOff (fp16Bits s)
    return buf
  return { fmt, rows, cols, hadBlock, bytes }

/-- Hadamard-rotated fused-dequant GEMV `y = (Wq H) (H x)` straight from packed `64 x 64` super-tile bytes. -/
def hadGemm? (t : PackedTile) (x : Array Float) : Option (Array Float) := do
  if x.size != t.cols then none
  let xr ← if t.isRotated then fwhtBlocks? x t.hadBlock else some x
  let g := t.fmt.grid
  return Array.ofFn (n := t.rows) fun r => Id.run do
    let mut acc := 0.0
    for cg in [0:t.colSuperTiles] do
      let codes := t.codesAt r.val cg
      let s := t.scaleAt r.val cg
      let mut part := 0.0
      for j in [0:superTileGroupSize] do
        part := part + g.level codes[j]! * xr[cg * superTileGroupSize + j]!
      acc := acc + s * part
    return acc

/-- Float reference GEMV `y = W x`. -/
def gemvRef (w : Array Float) (rows cols : Nat) (x : Array Float) : Array Float :=
  Array.ofFn (n := rows) fun r => dotRef (w.extract (r.val * cols) (r.val * cols + cols)) x

/-! ## `HQ_PAGE`: 4096 B Engram flash page -/

namespace HqPage

def pageBytes : Nat := 4096
def rowsPerPage : Nat := 60
def embedDim : Nat := 128
def slotBytes : Nat := 64          -- 128 x 4 bit
def groupSize : Nat := 64
def groupsPerRow : Nat := 2
def scaleOff : Nat := 3840         -- 60 x 64 B slots (64 B aligned at offset 0)
def headerOff : Nat := 4080        -- 60 x 2 x 2 B FP16 scales = 240 B
def crcOff : Nat := 4092           -- header: magic(4) pageIdx(4) rowCount(2) dim(2) crc32(4)
def magic : UInt32 := 0x4750494C   -- "LIPG" little-endian

def grid : QuantGrid := { levels := 16, offset := -8.0, symmetric := false }

/-- Bitwise reflected CRC-32 (IEEE 802.3, poly `0xEDB88320`) of `bytes[lo, hi)`. -/
def crc32 (bytes : ByteArray) (lo hi : Nat) : UInt32 := Id.run do
  let mut c : UInt32 := 0xFFFFFFFF
  for i in [lo:hi] do
    c := c ^^^ (bytes.get! i).toUInt32
    for _ in [0:8] do
      c := if c &&& 1 != 0 then (c >>> 1) ^^^ 0xEDB88320 else c >>> 1
  return c ^^^ 0xFFFFFFFF

/-- Build one page from `≤ 60` rows of `128` floats (unused slots/scales are zero). -/
def build? (pageIdx : Nat) (rows : Array (Array Float)) : Option ByteArray :=
  if rows.size > rowsPerPage || rows.any (·.size != embedDim) then
    none
  else some <| Id.run do
    let mut p := ByteArray.mk (Array.replicate pageBytes (0 : UInt8))
    for k in [0:rows.size] do
      let row := rows[k]!
      for gi in [0:groupsPerRow] do
        let (s, codes) := grid.quantizeGroup (row.extract (gi * groupSize) (gi * groupSize + groupSize)) fp16Round
        p := putU16LE p (scaleOff + (k * groupsPerRow + gi) * 2) (fp16Bits s)
        for i in [0:groupSize / 2] do
          let byte := UInt8.ofNat (codes[2 * i]! + 16 * codes[2 * i + 1]!)
          p := p.set! (k * slotBytes + gi * (groupSize / 2) + i) byte
    p := putU32LE p headerOff magic
    p := putU32LE p (headerOff + 4) (UInt32.ofNat pageIdx)
    p := putU16LE p (headerOff + 8) (UInt16.ofNat rows.size)
    p := putU16LE p (headerOff + 10) (UInt16.ofNat embedDim)
    p := putU32LE p crcOff (crc32 p 0 crcOff)
    return p

def pageIndex (p : ByteArray) : Nat := (getU32LE p (headerOff + 4)).toNat

def rowCount (p : ByteArray) : Nat := (getU16LE p (headerOff + 8)).toNat

/-- Size, magic, optional `expectedPageIdx`, geometry, and CRC32 check. -/
def verify (p : ByteArray) (expectedPageIdx? : Option Nat := none) : Bool :=
  p.size == pageBytes &&
  getU32LE p headerOff == magic &&
  (match expectedPageIdx? with | none => true | some exp => pageIndex p == exp) &&
  rowCount p ≤ rowsPerPage &&
  (getU16LE p (headerOff + 10)).toNat == embedDim &&
  getU32LE p crcOff == crc32 p 0 crcOff

/-- Raw `64 B` payload slot `k` (fails closed on bad page, pageIdx mismatch, or `k ≥ rowCount`). -/
def slot? (p : ByteArray) (k : Nat) (expectedPageIdx? : Option Nat := none) : Option ByteArray :=
  if verify p expectedPageIdx? && k < rowCount p then
    some (p.extract (k * slotBytes) (k * slotBytes + slotBytes))
  else
    none

/-- Dequantized 128-dim row `k`. -/
def extractRow? (p : ByteArray) (k : Nat) (expectedPageIdx? : Option Nat := none) : Option (Array Float) := do
  let s ← slot? p k expectedPageIdx?
  return Array.ofFn (n := embedDim) fun i =>
    let gi := i.val / groupSize
    let scale := fp16ToFloat (getU16LE p (scaleOff + (k * groupsPerRow + gi) * 2))
    let byte := (s.get! (i.val / 2)).toNat
    let u := if i.val % 2 == 0 then byte % 16 else byte / 16
    scale * grid.level u

end HqPage

/-! ## Differential self-tests -/

def lcgStep (s : UInt64) : UInt64 := s * 6364136223846793005 + 1442695040888963407

def uniform01 (s : UInt64) : Float :=
  ((s >>> 11).toFloat + 0.5) / 9007199254740992.0

/-- `n` deterministic Box-Muller Gaussians; every `outlierEvery`-th entry (if `> 0`) is scaled `x8`. -/
def gaussians (seed : UInt64) (n : Nat) (outlierEvery : Nat := 0) : Array Float := Id.run do
  let mut s := lcgStep (seed + 0x9E3779B97F4A7C15)
  let mut out : Array Float := Array.mkEmpty n
  for i in [0:n] do
    s := lcgStep s
    let u1 := uniform01 s
    s := lcgStep s
    let u2 := uniform01 s
    let z := Float.sqrt (-2.0 * Float.log u1) * Float.cos (6.283185307179586 * u2)
    let z := if outlierEvery > 0 && i % outlierEvery == outlierEvery - 1 then 8.0 * z else z
    out := out.push z
  return out

private def check (name : String) (ok : Bool) (detail : String := "") : IO Bool := do
  IO.println s!"[linfer-cpu-test] {if ok then "ok  " else "FAIL"} {name}{if detail.isEmpty then "" else " — " ++ detail}"
  return ok

def testFwht : IO Bool := do
  let mut ok := true
  for n in [32, 64, 128, 512, 2048] do
    let x := gaussians (UInt64.ofNat n) n
    let r := (fwhtNormalized? x).bind fwhtNormalized?
    let err := match r with | some y => maxAbsDiff y x | none => 1.0 / 0.0
    ok := (← check s!"fwht involution dim {n}" (err < 1.0e-6) s!"‖H(Hx)-x‖∞={err}") && ok
  for n in [0, 3, 48, 100, 2047] do
    ok := (← check s!"fwht rejects dim {n}" (fwhtNormalized? (Array.replicate n 1.0)).isNone) && ok
  return ok

def testRmsNorm : IO Bool := do
  let x := gaussians 7 64
  let w := (gaussians 8 64).map (· * 0.1)
  let one := Array.replicate 64 1.0
  let mut ok := true
  match rmsNormRef? x w (offsetOne := true), rmsNormRef? x (w.map (1.0 + ·)) (offsetOne := false) with
  | some a, some b =>
    ok := (← check "rmsNorm (1+w) offset == standard(1+w)" (maxAbsDiff a b < 1.0e-12)) && ok
  | _, _ => ok := (← check "rmsNorm offset/standard defined" false) && ok
  match rmsNormRef? x w (offsetOne := true), rmsNormRef? x w (offsetOne := false) with
  | some a, some b =>
    ok := (← check "rmsNorm offset differs from standard" (maxAbsDiff a b > 1.0e-3)) && ok
  | _, _ => ok := (← check "rmsNorm modes defined" false) && ok
  match rmsNormRef? x one (offsetOne := false) (eps := 0.0) with
  | some a =>
    let rms := Float.sqrt (dotRef a a / 64.0)
    ok := (← check "rmsNorm standard w=1 has unit RMS" (Float.abs (rms - 1.0) < 1.0e-12) s!"rms={rms}") && ok
  | none => ok := (← check "rmsNorm unit defined" false) && ok
  match rmsNormRef? x (Array.replicate 64 0.0) (offsetOne := true) (eps := 0.0) with
  | some a =>
    let rms := Float.sqrt (dotRef a a / 64.0)
    ok := (← check "rmsNorm offset w=0 has unit RMS" (Float.abs (rms - 1.0) < 1.0e-12)) && ok
  | none => ok := (← check "rmsNorm offset unit defined" false) && ok
  ok := (← check "rmsNorm rejects empty/mismatch"
    ((rmsNormRef? #[] #[]).isNone && (rmsNormRef? x (one.pop)).isNone)) && ok
  return ok

def testFp16 : IO Bool := do
  let cases : List (Float × UInt16) :=
    [(1.0, 0x3C00), (-2.0, 0xC000), (0.5, 0x3800), (65504.0, 0x7BFF),
     (6.103515625e-5, 0x0400), (5.960464477539063e-8, 0x0001), (0.0, 0x0000)]
  let ok := cases.all fun (v, h) => fp16Bits v == h && fp16ToFloat h == v
  let infPos := fp16ToFloat 0x7C00 == (1.0 / 0.0)
  let infNeg := fp16ToFloat 0xFC00 == (-1.0 / 0.0)
  let nanVal := fp16ToFloat 0x7E00
  let nanOk := nanVal != nanVal && fp16Bits (0.0 / 0.0) == 0x7E00
  let relOk := (gaussians 99 256).all fun v =>
    Float.abs (fp16Round v - v) ≤ Float.abs v * 4.9e-4 + 6.0e-8
  check "fp16 scale codec (incl. IEEE Inf/NaN)" (ok && infPos && infNeg && nanOk && relOk)

/-- Super-tile roundtrip / exact `BlockGraph.tiledBytes` byte-size / invariance / accuracy. -/
def testSuperTile (fmt : TileFmt) (rows cols hadBlock : Nat) (cosThr : Float) (seed : UInt64) :
    IO Bool := do
  let tag := s!"{fmt.name} [{rows}x{cols}] had{hadBlock}"
  let useHad := fmt.rotated || (fmt == .hq4 && hadBlock > 0)
  let w := gaussians seed (rows * cols) (if useHad then 61 else 0)
  let x := gaussians (seed + 1) cols
  match quantizeTile? fmt w rows cols hadBlock with
  | none => check s!"{tag} quantize" false
  | some t =>
    let mut ok := true
    let nST := (rows / 64) * (cols / 64)
    let numGroups := rows * (cols / 64)
    let scaleBytes := numGroups * 2
    let expectedTotal := fmt.toQuantFormat.tiledBytes rows cols
    ok := (← check s!"{tag} exact BlockGraph.tiledBytes & inline FP16 scales"
      (t.bytes.size == expectedTotal &&
       t.bytes.size == nST * fmt.superTileTotalBytes &&
       fmt.superTileTotalBytes == fmt.toQuantFormat.superTileBytes &&
       scaleBytes == nST * superTileScaleBytes &&
       t.bytes.size % 128 == 0)
      s!"{t.bytes.size} B ({nST} super-tiles, {scaleBytes} B inline FP16 scales)") && ok
    let codes := t.unpackCodes
    let wr := (if useHad then fwhtBlocks? w hadBlock else some w).getD #[]
    let mut direct : Array Nat := #[]
    let mut repacked := ByteArray.mk (Array.replicate t.bytes.size (0 : UInt8))
    for r in [0:rows] do
      for cg in [0:cols / 64] do
        let s := t.scaleAt r cg
        let sb := t.scaleBitsAt r cg
        let start := r * cols + cg * 64
        direct := direct ++ fmt.grid.codesFor (wr.extract start (start + 64)) s
        let pBytes := packGroup64 fmt (codes.extract start (start + 64))
        let planeOff := PackedTile.groupPlaneOffset fmt cols r cg
        for i in [0:pBytes.size] do
          repacked := repacked.set! (planeOff + i) pBytes[i]!
        repacked := putU16LE repacked (PackedTile.groupScaleOffset fmt cols r cg) sb
    ok := (← check s!"{tag} full bytes+scales roundtrip"
      (repacked.data == t.bytes.data && codes == direct)) && ok
    let xr := (if useHad then fwhtBlocks? x hadBlock else some x).getD #[]
    let mut ipErr := 0.0
    for r in [0:rows] do
      let row := w.extract (r * cols) (r * cols + cols)
      let d := Float.abs (dotRef (wr.extract (r * cols) (r * cols + cols)) xr - dotRef row x)
      if d > ipErr then ipErr := d
    ok := (← check s!"{tag} |<Hw,Hx>-<w,x>|" (ipErr < 1.0e-5) s!"max={ipErr}") && ok
    let wCos := match t.dequantizeOriginal? with | some wd => cosineSim wd w | none => 0.0
    let yRef := gemvRef w rows cols x
    let yCos := match hadGemm? t x with | some y => cosineSim y yRef | none => 0.0
    let yDeq := match t.dequantizeOriginal? with
      | some wd => maxAbsDiff (gemvRef wd rows cols x) ((hadGemm? t x).getD #[])
      | none => 1.0 / 0.0
    ok := (← check s!"{tag} weight cosine ≥ {cosThr}" (wCos >= cosThr) s!"cos={wCos}") && ok
    ok := (← check s!"{tag} GEMM cosine ≥ {cosThr}" (yCos >= cosThr) s!"cos={yCos}") && ok
    ok := (← check s!"{tag} fused GEMM == dequant GEMV" (yDeq < 1.0e-9) s!"Δ∞={yDeq}") && ok
    return ok

def testShapeRejection : IO Bool := do
  let bad := [(128, 32), (64, 32), (64, 96), (0, 64), (64, 0)]
  let ok1 := bad.all fun (r, c) => (quantizeTile? .hq4 (Array.replicate (r * c) 1.0) r c).isNone
  let ok2 := (quantizeTile? .hq4 (Array.replicate 100 1.0) 64 64).isNone
  let ok3 := (quantizeTile? .hq3Had (Array.replicate (64 * 64) 1.0) 64 64 (hadBlock := 128)).isNone
  check "super-tile 64x64 shape rejection" (ok1 && ok2 && ok3)

def testPage : IO Bool := do
  let rows : Array (Array Float) := Array.ofFn (n := HqPage.rowsPerPage) fun k =>
    gaussians (1000 + UInt64.ofNat k.val) HqPage.embedDim
  match HqPage.build? 17 rows with
  | none => check "HQ_PAGE build" false
  | some p =>
    let mut ok := true
    ok := (← check "HQ_PAGE 4096 B, header, pageIdx, CRC32"
      (p.size == 4096 && HqPage.verify p (some 17) && !HqPage.verify p (some 18) &&
       HqPage.rowCount p == 60 && HqPage.pageIndex p == 17 &&
       HqPage.scaleOff + 240 == HqPage.headerOff && HqPage.crcOff + 4 == 4096)) && ok
    ok := (← check "HQ_PAGE crc32 known vector"
      (HqPage.crc32 "123456789".toUTF8 0 9 == 0xCBF43926)) && ok
    let mut minCos := 1.0
    let mut exact := true
    for k in [0:60] do
      match HqPage.extractRow? p k (some 17) with
      | none => exact := false
      | some y =>
        let c := cosineSim y rows[k]!
        if c < minCos then minCos := c
        for gi in [0:2] do
          let grp := rows[k]!.extract (gi * 64) (gi * 64 + 64)
          let (s, codes) := HqPage.grid.quantizeGroup grp fp16Round
          let ref := codes.map (fun u => s * HqPage.grid.level u)
          if maxAbsDiff ref (y.extract (gi * 64) (gi * 64 + 64)) != 0.0 then exact := false
    ok := (← check "HQ_PAGE 60-slot extraction exact" exact) && ok
    ok := (← check "HQ_PAGE per-row cosine ≥ 0.99" (minCos >= 0.99) s!"min cos={minCos}") && ok
    let corrupt := p.set! 1234 ((p.get! 1234) ^^^ 0x10)
    ok := (← check "HQ_PAGE rejects corruption / wrong pageIdx / OOB slot"
      (!HqPage.verify corrupt && (HqPage.extractRow? corrupt 0).isNone &&
       (HqPage.extractRow? p 0 (some 99)).isNone &&
       (HqPage.extractRow? p 60).isNone &&
       (HqPage.build? 0 (rows.push rows[0]!)).isNone)) && ok
    return ok

/-- Run all CPU tile reference self-tests (including Qwen4 `.fullVector` `hadBlock = 512` & `2048`). -/
def runCpuTileSelfTests : IO Bool := do
  let mut ok := true
  ok := (← testFwht) && ok
  ok := (← testRmsNorm) && ok
  ok := (← testFp16) && ok
  ok := (← testShapeRejection) && ok
  ok := (← testSuperTile .hq4 64 64 0 0.992 11) && ok
  ok := (← testSuperTile .hq4 64 64 64 0.992 14) && ok
  ok := (← testSuperTile .hq3Had 64 64 64 0.980 12) && ok
  ok := (← testSuperTile .hq2Had 64 64 64 0.930 13) && ok
  ok := (← testSuperTile .hq4 128 128 0 0.992 21) && ok
  ok := (← testSuperTile .hq4 128 128 64 0.992 24) && ok
  ok := (← testSuperTile .hq3Had 128 512 512 0.980 22) && ok
  ok := (← testSuperTile .hq2Had 64 2048 2048 0.930 23) && ok
  ok := (← testPage) && ok
  return ok

/-- `linfer-cpu-test` entry point (root-namespace `main` lives in `LeanInfer.Cpu.CpuTestCli` so
    modules that import this reference can define their own entry point). -/
def cpuTestCli : IO UInt32 := do
  if ← runCpuTileSelfTests then
    IO.println "[linfer-cpu-test] PASS"
    return 0
  else
    IO.println "[linfer-cpu-test] FAIL"
    return 1

end LeanInfer.Cpu
