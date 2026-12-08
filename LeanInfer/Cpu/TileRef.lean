import LeanInfer.IR.BlockGraph
import LeanInfer.Cpu.RefEval

/-!
# CPU reference for Hexagon HMX 4-tile super-tiles

Pure-Lean executable oracle for the clean-slate tiled weight formats:

* `HQ4`     — 4-bit signed grid `[-8, 7]`, per-group-32 scale, nibble-packed.
* `HQ3_HAD` — 3-bit signed grid `[-4, 3]`, per-group-32 scale, 3 bit-planes per group,
              Walsh-Hadamard rotation of the input dimension (block 32 or 128).
* `HQ2_HAD` — 2-bit uniform mid-riser grid `{-1.5, -0.5, 0.5, 1.5}`, per-group-32 scale,
              2 bit-planes per group, Walsh-Hadamard rotation.
* `HQ_PAGE` — 4096 B Engram flash page: `60` rows x `128`-dim 4-bit `64 B` payload slots,
              `60 x 2` FP16 group-64 scales, 16 B header with CRC32.

Super-tile geometry: `128` rows x `32` cols (`4` stacked `32x32` HMX tiles). Each row of a
super-tile is exactly one 32-weight quantization group, so a super-tile holds `128` groups:
`2048 B` (`HQ4`), `1536 B` (`HQ3_HAD`), `1024 B` (`HQ2_HAD`) of packed codes — always a multiple
of 128 bytes. Matrices `[rows, cols]` with `rows % 128 = 0` and `cols % 32 = 0` are stored as a
row-major grid of super-tiles.

Hadamard GEMM: with `H` the block-diagonal normalized Walsh-Hadamard matrix (`H = Hᵀ`, `H H = I`),
`y = W x = (W H) (H x)`; we quantize `W H` and rotate activations online.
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

/-- Round-to-nearest encode of a finite `Float` to IEEE binary16 bits (saturates at `±65504`). -/
def fp16Bits (x : Float) : UInt16 :=
  let sign : UInt16 := if x < 0.0 then 0x8000 else 0
  let a := Float.abs x
  if a == 0.0 || a != a then
    sign
  else if a >= 65504.0 then
    sign ||| 0x7BFF
  else
    let (_, e) := a.frExp          -- a = m * 2^e, m ∈ [0.5, 1)
    let ex := e - 1                -- a = 1.f * 2^ex
    if ex < -14 then
      -- subnormal: a = mant * 2^-24 (mant = 1024 rolls over into the smallest normal)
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

/-- Decode IEEE binary16 bits (finite values only; inf/NaN exponents decode as `±65536 * 1.f`). -/
def fp16ToFloat (h : UInt16) : Float :=
  let sign := if h &&& 0x8000 != 0 then -1.0 else 1.0
  let ex := ((h >>> 10) &&& 0x1F).toNat
  let mant := Float.ofNat (h &&& 0x3FF).toNat
  if ex == 0 then
    sign * Float.scaleB mant (-24)
  else
    sign * Float.scaleB (1.0 + mant / 1024.0) ((ex : Int) - 15)

/-- Round a scale through binary16. -/
def fp16Round (x : Float) : Float := fp16ToFloat (fp16Bits x)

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

/-- MSE-optimal (grid-searched + least-squares refined) signed group scale.
    `roundScale` models the storage precision of the scale (e.g. `fp16Round`); codes are always
    computed against the *stored* scale so dequantization is exactly reproducible. -/
def quantizeGroup (g : QuantGrid) (vs : Array Float)
    (roundScale : Float → Float := id) : Float × Array Nat :=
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
        -- Least-squares refinement of the scale for the chosen code assignment.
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

/-! ## Super-tile formats -/

/-- Reference HMX super-tile weight formats. -/
inductive TileFmt where
  | hq4
  | hq3Had
  | hq2Had
  deriving Repr, DecidableEq, Inhabited, BEq

namespace TileFmt

def name : TileFmt → String
  | .hq4 => "HQ4"
  | .hq3Had => "HQ3_HAD"
  | .hq2Had => "HQ2_HAD"

def bits : TileFmt → Nat
  | .hq4 => 4
  | .hq3Had => 3
  | .hq2Had => 2

def grid : TileFmt → QuantGrid
  | .hq4    => { levels := 16, offset := -8.0, symmetric := false }  -- [-8, 7]
  | .hq3Had => { levels := 8,  offset := -4.0, symmetric := false }  -- [-4, 3]
  | .hq2Had => { levels := 4,  offset := -1.5, symmetric := true }   -- {±0.5, ±1.5}

def rotated : TileFmt → Bool
  | .hq4 => false
  | _ => true

/-- Packed bytes of one 32-weight group. -/
def groupBytes (f : TileFmt) : Nat := 4 * f.bits

/-- Packed code bytes of one `128 x 32` super-tile (`128` groups). -/
def superTilePlaneBytes (f : TileFmt) : Nat := 128 * f.groupBytes

def toQuantFormat : TileFmt → QuantFormat
  | .hq4 => .hq4Tile
  | .hq3Had => .hq3Had
  | .hq2Had => .hq2Had

end TileFmt

/-- Pack 32 codes: nibbles (`HQ4`, low nibble = even index) or `bits` LSB-first bit-planes of
    four bytes each (`HQ3_HAD`, `HQ2_HAD`; plane `p` byte `b` bit `j` = bit `p` of code `8b + j`). -/
def packGroup (fmt : TileFmt) (codes : Array Nat) : Array UInt8 :=
  match fmt with
  | .hq4 =>
    Array.ofFn (n := 16) fun i =>
      UInt8.ofNat ((codes[2 * i.val]! % 16) + 16 * (codes[2 * i.val + 1]! % 16))
  | _ =>
    Array.ofFn (n := fmt.groupBytes) fun idx =>
      let p := idx.val / 4
      let b := idx.val % 4
      UInt8.ofNat <| (List.range 8).foldl
        (fun acc j => acc + (((codes[8 * b + j]! >>> p) % 2) <<< j)) 0

/-- Inverse of `packGroup` reading `fmt.groupBytes` bytes at `base`. -/
def unpackGroup (fmt : TileFmt) (bytes : ByteArray) (base : Nat) : Array Nat :=
  match fmt with
  | .hq4 =>
    Array.ofFn (n := 32) fun i =>
      let byte := (bytes.get! (base + i.val / 2)).toNat
      if i.val % 2 == 0 then byte % 16 else byte / 16
  | _ =>
    Array.ofFn (n := 32) fun i =>
      let b := i.val / 8
      let j := i.val % 8
      (List.range fmt.bits).foldl
        (fun acc p => acc + ((((bytes.get! (base + 4 * p + b)).toNat >>> j) % 2) <<< p)) 0

/-- Packed `[rows, cols]` matrix as a row-major grid of `128 x 32` super-tiles.
    `scales[r * (cols / 32) + cg]` is the (signed) scale of row `r`, column group `cg`. -/
structure PackedTile where
  fmt      : TileFmt
  rows     : Nat
  cols     : Nat
  hadBlock : Nat
  planes   : ByteArray
  scales   : Array Float

namespace PackedTile

def colGroups (t : PackedTile) : Nat := t.cols / 32

def numSuperTiles (t : PackedTile) : Nat := (t.rows / 128) * t.colGroups

/-- Byte offset of group (`r`, `cg`): super-tile `(r / 128, cg)` then row `r % 128` inside it. -/
def groupOffset (fmt : TileFmt) (cols r cg : Nat) : Nat :=
  ((r / 128) * (cols / 32) + cg) * fmt.superTilePlaneBytes + (r % 128) * fmt.groupBytes

def codesAt (t : PackedTile) (r cg : Nat) : Array Nat :=
  unpackGroup t.fmt t.planes (groupOffset t.fmt t.cols r cg)

/-- All codes in row-major `[rows, cols]` order. -/
def unpackCodes (t : PackedTile) : Array Nat := Id.run do
  let mut out : Array Nat := Array.mkEmpty (t.rows * t.cols)
  for r in [0:t.rows] do
    for cg in [0:t.colGroups] do
      out := out ++ t.codesAt r cg
  return out

/-- Dequantized weights in the stored (rotated, if `fmt.rotated`) domain. -/
def dequantize (t : PackedTile) : Array Float := Id.run do
  let g := t.fmt.grid
  let mut out : Array Float := Array.mkEmpty (t.rows * t.cols)
  for r in [0:t.rows] do
    for cg in [0:t.colGroups] do
      let s := t.scales[r * t.colGroups + cg]!
      out := out ++ (t.codesAt r cg).map (fun u => s * g.level u)
  return out

/-- Dequantized weights mapped back to the original domain (`W ≈ Wq H`, since `H H = I`). -/
def dequantizeOriginal? (t : PackedTile) : Option (Array Float) :=
  if t.fmt.rotated then fwhtBlocks? t.dequantize t.hadBlock else some t.dequantize

end PackedTile

/-- Valid super-tiled shape: non-empty, `rows % 128 = 0`, `cols % 32 = 0`. -/
def superTileShapeOk (rows cols : Nat) : Bool :=
  rows > 0 && cols > 0 && rows % 128 == 0 && cols % 32 == 0

/-- Quantize + pack a row-major `[rows, cols]` matrix. Rotated formats first apply block-diagonal
    normalized FWHT (`hadBlock ∈ {32, 128, ...}` dividing `cols`) along the input dimension. -/
def quantizeTile? (fmt : TileFmt) (w : Array Float) (rows cols : Nat)
    (hadBlock : Nat := 32) : Option PackedTile := do
  if !superTileShapeOk rows cols || w.size != rows * cols then none
  if fmt.rotated && (cols % hadBlock != 0 || !ModelArchSpec.isPowerOfTwo hadBlock) then none
  let wr ← if fmt.rotated then fwhtBlocks? w hadBlock else some w
  let g := fmt.grid
  let colGroups := cols / 32
  let total := (rows / 128) * colGroups * fmt.superTilePlaneBytes
  let (planes, scales) := Id.run do
    let mut planes := ByteArray.mk (Array.replicate total (0 : UInt8))
    let mut scales : Array Float := Array.replicate (rows * colGroups) 0.0
    for r in [0:rows] do
      for cg in [0:colGroups] do
        let start := r * cols + cg * 32
        let (s, codes) := g.quantizeGroup (wr.extract start (start + 32))
        scales := scales.set! (r * colGroups + cg) s
        let base := PackedTile.groupOffset fmt cols r cg
        let bytes := packGroup fmt codes
        for i in [0:bytes.size] do
          planes := planes.set! (base + i) bytes[i]!
    return (planes, scales)
  return { fmt, rows, cols, hadBlock, planes, scales }

/-- Hadamard-rotated fused-dequant GEMV `y = (Wq H) (H x)` straight from packed bit-planes. -/
def hadGemm? (t : PackedTile) (x : Array Float) : Option (Array Float) := do
  if x.size != t.cols then none
  let xr ← if t.fmt.rotated then fwhtBlocks? x t.hadBlock else some x
  let g := t.fmt.grid
  return Array.ofFn (n := t.rows) fun r => Id.run do
    let mut acc := 0.0
    for cg in [0:t.colGroups] do
      let codes := t.codesAt r.val cg
      let mut part := 0.0
      for j in [0:32] do
        part := part + g.level codes[j]! * xr[cg * 32 + j]!
      acc := acc + t.scales[r.val * t.colGroups + cg]! * part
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

def setU16 (b : ByteArray) (off : Nat) (v : UInt16) : ByteArray :=
  (b.set! off v.toUInt8).set! (off + 1) (v >>> 8).toUInt8

def setU32 (b : ByteArray) (off : Nat) (v : UInt32) : ByteArray :=
  let b := setU16 b off v.toUInt16
  setU16 b (off + 2) (v >>> 16).toUInt16

def getU16 (b : ByteArray) (off : Nat) : UInt16 :=
  (b.get! off).toUInt16 ||| ((b.get! (off + 1)).toUInt16 <<< 8)

def getU32 (b : ByteArray) (off : Nat) : UInt32 :=
  (getU16 b off).toUInt32 ||| ((getU16 b (off + 2)).toUInt32 <<< 16)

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
        p := setU16 p (scaleOff + (k * groupsPerRow + gi) * 2) (fp16Bits s)
        for i in [0:groupSize / 2] do
          let byte := UInt8.ofNat (codes[2 * i]! + 16 * codes[2 * i + 1]!)
          p := p.set! (k * slotBytes + gi * (groupSize / 2) + i) byte
    p := setU32 p headerOff magic
    p := setU32 p (headerOff + 4) (UInt32.ofNat pageIdx)
    p := setU16 p (headerOff + 8) (UInt16.ofNat rows.size)
    p := setU16 p (headerOff + 10) (UInt16.ofNat embedDim)
    p := setU32 p crcOff (crc32 p 0 crcOff)
    return p

/-- Size, magic, geometry and CRC32 check. -/
def verify (p : ByteArray) : Bool :=
  p.size == pageBytes &&
  getU32 p headerOff == magic &&
  (getU16 p (headerOff + 8)).toNat ≤ rowsPerPage &&
  (getU16 p (headerOff + 10)).toNat == embedDim &&
  getU32 p crcOff == crc32 p 0 crcOff

def rowCount (p : ByteArray) : Nat := (getU16 p (headerOff + 8)).toNat

/-- Raw `64 B` payload slot `k` (fails closed on bad page or `k ≥ rowCount`). -/
def slot? (p : ByteArray) (k : Nat) : Option ByteArray :=
  if verify p && k < rowCount p then some (p.extract (k * slotBytes) (k * slotBytes + slotBytes)) else none

/-- Dequantized 128-dim row `k`. -/
def extractRow? (p : ByteArray) (k : Nat) : Option (Array Float) := do
  let s ← slot? p k
  return Array.ofFn (n := embedDim) fun i =>
    let gi := i.val / groupSize
    let scale := fp16ToFloat (getU16 p (scaleOff + (k * groupsPerRow + gi) * 2))
    let byte := (s.get! (i.val / 2)).toNat
    let u := if i.val % 2 == 0 then byte % 16 else byte / 16
    scale * grid.level u

end HqPage

/-! ## Differential self-tests -/

/-- Deterministic LCG uniform in `(0, 1)`. -/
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
  for n in [32, 128, 2048] do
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
  let relOk := (gaussians 99 256).all fun v =>
    Float.abs (fp16Round v - v) ≤ Float.abs v * 4.9e-4 + 6.0e-8
  check "fp16 scale codec" (ok && relOk)

/-- Super-tile roundtrip / invariance / accuracy for one format and shape. -/
def testSuperTile (fmt : TileFmt) (rows cols hadBlock : Nat) (cosThr : Float) (seed : UInt64) :
    IO Bool := do
  let tag := s!"{fmt.name} [{rows}x{cols}] had{hadBlock}"
  -- HQ4 is unrotated: plain Gaussian rows. Rotated formats get outlier-laden rows (rotation spreads them).
  let w := gaussians seed (rows * cols) (if fmt.rotated then 61 else 0)
  let x := gaussians (seed + 1) cols
  match quantizeTile? fmt w rows cols hadBlock with
  | none => check s!"{tag} quantize" false
  | some t =>
    let mut ok := true
    let nST := (rows / 128) * (cols / 32)
    ok := (← check s!"{tag} packed bytes" (t.planes.size == nST * fmt.superTilePlaneBytes &&
      t.planes.size % 128 == 0 &&
      fmt.superTilePlaneBytes + 128 == fmt.toQuantFormat.superTileBytes)
      s!"{t.planes.size} B / {nST} super-tiles") && ok
    -- pack -> unpack -> repack byte-exact roundtrip, and codes match a direct re-quantization
    let codes := t.unpackCodes
    let wr := (if fmt.rotated then fwhtBlocks? w hadBlock else some w).getD #[]
    let mut direct : Array Nat := #[]
    let mut repacked := ByteArray.mk (Array.replicate t.planes.size (0 : UInt8))
    for r in [0:rows] do
      for cg in [0:cols / 32] do
        let s := t.scales[r * (cols / 32) + cg]!
        let start := r * cols + cg * 32
        direct := direct ++ fmt.grid.codesFor (wr.extract start (start + 32)) s
        let bytes := packGroup fmt (codes.extract start (start + 32))
        let base := PackedTile.groupOffset fmt cols r cg
        for i in [0:bytes.size] do
          repacked := repacked.set! (base + i) bytes[i]!
    ok := (← check s!"{tag} pack->unpack->pack roundtrip"
      (repacked.data == t.planes.data && codes == direct)) && ok
    -- Hadamard inner-product invariance on every row
    let xr := (if fmt.rotated then fwhtBlocks? x hadBlock else some x).getD #[]
    let mut ipErr := 0.0
    for r in [0:rows] do
      let row := w.extract (r * cols) (r * cols + cols)
      let d := Float.abs (dotRef (wr.extract (r * cols) (r * cols + cols)) xr - dotRef row x)
      if d > ipErr then ipErr := d
    ok := (← check s!"{tag} |<Hw,Hx>-<w,x>|" (ipErr < 1.0e-5) s!"max={ipErr}") && ok
    -- weight-space and GEMM-output accuracy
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
  let bad := [(64, 32), (128, 48), (0, 32), (128, 0)]
  let ok1 := bad.all fun (r, c) => (quantizeTile? .hq4 (Array.replicate (r * c) 1.0) r c).isNone
  let ok2 := (quantizeTile? .hq4 (Array.replicate 100 1.0) 128 32).isNone
  let ok3 := (quantizeTile? .hq3Had (Array.replicate (128 * 32) 1.0) 128 32 (hadBlock := 128)).isNone
  check "super-tile shape rejection" (ok1 && ok2 && ok3)

def testPage : IO Bool := do
  let rows : Array (Array Float) := Array.ofFn (n := HqPage.rowsPerPage) fun k =>
    gaussians (1000 + UInt64.ofNat k.val) HqPage.embedDim
  match HqPage.build? 17 rows with
  | none => check "HQ_PAGE build" false
  | some p =>
    let mut ok := true
    ok := (← check "HQ_PAGE 4096 B, header, CRC32"
      (p.size == 4096 && HqPage.verify p && HqPage.rowCount p == 60 &&
       HqPage.getU32 p (HqPage.headerOff + 4) == 17 &&
       HqPage.scaleOff + 240 == HqPage.headerOff && HqPage.crcOff + 4 == 4096)) && ok
    ok := (← check "HQ_PAGE crc32 known vector"
      (HqPage.crc32 "123456789".toUTF8 0 9 == 0xCBF43926)) && ok
    -- slot extraction must reproduce exactly the stored quantization
    let mut minCos := 1.0
    let mut exact := true
    for k in [0:60] do
      match HqPage.extractRow? p k with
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
    ok := (← check "HQ_PAGE rejects corruption / OOB slot"
      (!HqPage.verify corrupt && (HqPage.extractRow? corrupt 0).isNone &&
       (HqPage.extractRow? p 60).isNone &&
       (HqPage.build? 0 (rows.push rows[0]!)).isNone)) && ok
    return ok

/-- Run all CPU tile reference self-tests. -/
def runCpuTileSelfTests : IO Bool := do
  let mut ok := true
  ok := (← testFwht) && ok
  ok := (← testRmsNorm) && ok
  ok := (← testFp16) && ok
  ok := (← testShapeRejection) && ok
  ok := (← testSuperTile .hq4 128 32 32 0.995 11) && ok
  ok := (← testSuperTile .hq3Had 128 32 32 0.985 12) && ok
  ok := (← testSuperTile .hq2Had 128 32 32 0.93 13) && ok
  ok := (← testSuperTile .hq4 256 64 32 0.995 21) && ok
  ok := (← testSuperTile .hq3Had 256 128 128 0.985 22) && ok
  ok := (← testSuperTile .hq2Had 256 128 128 0.93 23) && ok
  ok := (← testPage) && ok
  return ok

end LeanInfer.Cpu

def main : IO UInt32 := do
  if ← LeanInfer.Cpu.runCpuTileSelfTests then
    IO.println "[linfer-cpu-test] PASS"
    return 0
  else
    IO.println "[linfer-cpu-test] FAIL"
    return 1
