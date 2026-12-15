import LeanInfer.Packer.Safetensors

/-!
# `LeanInfer.Packer.Packer` — Wave 2 offline packer core (`BF16 + Hessian → .linfer`)

This module turns float tensors plus importance statistics into validated `.linfer` v2 payloads and
emits a complete container:

* `quantizeGroupWeighted` — diagonal-Hessian-weighted group-64 search (`HQ4` / `HQ8`).
* `rotatedHessianGroup?` + `refineCodesDense` + `quantizeGroupRotated` — dense rotated-domain
  Hessian scale search, least-squares scale update, and coordinate descent for the
  Hadamard-rotated formats (`HQ2_HAD` / `HQ3_HAD` / rotated `HQ4`).
* `quantizeTileWeighted?` — Hessian-aware super-tile packer producing exactly
  `QuantFormat.tiledBytes rows cols` bytes with inline FP16 group-64 scales.
* `packBf16Payload?` / `packF32Payload?` — 128-byte-aligned raw scalar payloads.
* `packHqPagePayload?` — 4096-byte `HQ_PAGE` Engram pages via `LeanInfer.Cpu.HqPage`.
* `planLinferLayout?` / `emitLinferFile` — VA-bank allocation, directory validation, and a
  memory-bounded two-pass writer (payload region to a temporary file, then directory + copy).

## Why rotated formats need the dense Hessian

The packer stores `W' = W R` with `R` a blockwise normalized Walsh-Hadamard transform, and the
runtime evaluates `W x = W' (R x)`. With an input-domain diagonal Hessian `H = diag(h)` the error
objective is `tr(ΔW' (R H R) ΔW'ᵀ)`, i.e. the rotated-domain Hessian is `H' = R diag(h) R`.

Its diagonal is **constant**: `H'ₐₐ = Σₖ Rₖₐ² hₖ = mean(h)`, because every entry of a normalized
Hadamard matrix has magnitude `1/√N`. So a diagonal weighting in the rotated domain carries no
information and would silently reduce to unweighted MSE. The off-diagonal structure is what matters,
and it collapses to a single transform: with `sₖₐ sₖ_b = s_{k, a⊕b}` we get
`H'ₐ_b = (1/N) Σₖ hₖ s_{k, a⊕b} = fwhtNorm(h)[a ⊕ b] / √N`.

`rotatedHessianGroup?` materializes only the `64 × 64` sub-block a group needs,
`refineCodesDense` performs bounded coordinate descent on the residual quadratic form `Δᵀ H' Δ`
(`Δᵢ = vᵢ - s·level(cᵢ)`), and `quantizeGroupRotated` searches scale seeds around the unweighted
scale plus the `H'`-weighted least-squares scale `(vᵀ H' ℓ) / (ℓᵀ H' ℓ)`. Uniform or degenerate
importance blocks short-circuit to the unweighted quantizer, and every candidate is accepted only
when `Δᵀ H' Δ` strictly improves over the unweighted baseline.
-/

namespace LeanInfer.Packer

open LeanInfer.IR
open LeanInfer.Cpu
open LeanInfer.Pack
open LeanInfer.Targets
open LeanInfer.Planner

/-! ## Alignment -/

/-- Round `v` up to the next multiple of `a` (`a = 0` is a no-op). -/
def alignUp (v a : Nat) : Nat :=
  if a == 0 then v else ((v + a - 1) / a) * a

/-! ## Hessian-weighted group-64 quantization -/


/-- Hessian-weighted squared error `Σᵢ wᵢ (vᵢ - s·level(cᵢ))²` over the common prefix. -/
def wsse (g : QuantGrid) (vs ws : Array Float) (s : Float) (codes : Array Nat) : Float := Id.run do
  let n := min vs.size (min ws.size codes.size)
  let mut acc := 0.0
  for i in [0:n] do
    let d := vs[i]! - s * g.level codes[i]!
    acc := acc + ws[i]! * d * d
  return acc

/-- Importance-weighted analogue of `QuantGrid.quantizeGroup`: minimizes `Σᵢ wᵢ (vᵢ - s·level(cᵢ))²`
    over the same ratio grid plus a weighted least-squares refinement, with every candidate scale
    rounded through `roundScale` before code assignment so the packed FP16 scale reproduces the
    exact dequantization. Non-positive weights are clamped to `0`; a degenerate (all-zero or
    mismatched-length) weight vector falls back to the unweighted search. -/
def quantizeGroupWeighted (g : QuantGrid) (vs ws : Array Float)
    (roundScale : Float → Float := fp16Round) : Float × Array Nat :=
  let w := ws.map (fun x => if x > 0.0 then x else 0.0)
  let wsum := w.foldl (fun acc x => acc + x) 0.0
  if w.size != vs.size || wsum == 0.0 then
    g.quantizeGroup vs roundScale
  else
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
      let mut bestErr := wsse g vs w s0 c0
      for sgn in signs do
        for k in [0:33] do
          let ratio := 0.5 + 0.025 * Float.ofNat k
          let s := roundScale (sgn * base * ratio)
          let codes := g.codesFor vs s
          let err := wsse g vs w s codes
          if err < bestErr then
            best := (s, codes)
            bestErr := err
          let mut num := 0.0
          let mut den := 0.0
          for i in [0:vs.size] do
            let l := g.level codes[i]!
            num := num + w[i]! * vs[i]! * l
            den := den + w[i]! * l * l
          if den > 0.0 then
            let s2 := roundScale (num / den)
            let codes2 := g.codesFor vs s2
            let err2 := wsse g vs w s2 codes2
            if err2 < bestErr then
              best := (s2, codes2)
              bestErr := err2
      return best


/-! ## Rotated-domain dense Hessian refinement -/

/-- `64 × 64` rotated-domain Hessian sub-block `H' = R diag(h) R` for the group at offset `off`
    inside a rotation block of `hBlock`. Uses the identity `H'ₐ_b = fwhtNorm(h)[a ⊕ b] / √N`, so a
    single transform of the block serves every group inside it. Fails closed on non-power-of-two
    blocks or out-of-range group offsets. -/
def rotatedHessianGroup? (hBlock : Array Float) (off n : Nat) : Option (Array (Array Float)) :=
  Id.run do
    let N := hBlock.size
    if N == 0 || !ModelArchSpec.isPowerOfTwo N then return none
    if off + n > N then return none
    let u ← match fwhtNormalized? hBlock with
      | some v => pure v
      | none => return none
    let scale := 1.0 / Float.sqrt (Float.ofNat N)
    let mut out : Array (Array Float) := Array.mkEmpty n
    for a in [0:n] do
      let mut row : Array Float := Array.mkEmpty n
      for b in [0:n] do
        row := row.push (u[(off + a) ^^^ (off + b)]! * scale)
      out := out.push row
    return some out

/-- Reconstruction error vector `Δᵢ = vᵢ - s·level(cᵢ)`. -/
def deltaVec (g : QuantGrid) (vs : Array Float) (s : Float) (codes : Array Nat) : Array Float :=
  Array.ofFn (n := min vs.size codes.size) fun i => vs[i]! - s * g.level codes[i]!

/-- Quadratic form `Δᵀ H Δ`. -/
def denseQuad (H : Array (Array Float)) (d : Array Float) : Float := Id.run do
  let n := min H.size d.size
  let mut acc := 0.0
  for i in [0:n] do
    let row := H[i]!
    let mut inner := 0.0
    for j in [0:n] do
      inner := inner + row[j]! * d[j]!
    acc := acc + d[i]! * inner
  return acc

/-- Bounded coordinate descent over group codes minimizing `Δᵀ H Δ` at a fixed scale `s`,
    where `Δᵢ = vᵢ - s·level(cᵢ)` is the reconstruction residual.
    Updating `Δᵢ` from `dᵢ` to `c = vᵢ - s·level(u)` changes `Δᵀ H Δ` by
    `(c - dᵢ)((c + dᵢ)Hᵢᵢ + 2 Σ_{j≠i} Hᵢⱼ Δⱼ)`, so each candidate costs `O(n)`
    (proved over exact integers in `LeanInfer.Proofs.coordResidualDelta_exact`). -/
def refineCodesDense (g : QuantGrid) (vs : Array Float) (H : Array (Array Float)) (s : Float)
    (codes : Array Nat) (passes : Nat := 2) : Array Nat := Id.run do
  let n := min vs.size (min H.size codes.size)
  let mut cs := codes
  let mut d := deltaVec g vs s cs
  for _ in [0:passes] do
    let mut changed := false
    for i in [0:n] do
      let row := H[i]!
      let mut cross := 0.0
      for j in [0:n] do
        if j != i then
          cross := cross + row[j]! * d[j]!
      let hii := row[i]!
      let di := d[i]!
      let vi := vs[i]!
      let mut bestU := cs[i]!
      let mut bestObj := 0.0
      for u in [0:g.levels] do
        let cand := vi - s * g.level u
        let obj := (cand - di) * ((cand + di) * hii + 2.0 * cross)
        if obj < bestObj then
          bestObj := obj
          bestU := u
      if bestU != cs[i]! then
        cs := cs.set! i bestU
        d := d.set! i (vi - s * g.level bestU)
        changed := true
    if !changed then
      return cs
  return cs

/-- Closed-form `H`-weighted least-squares scale `(vᵀ H ℓ) / (ℓᵀ H ℓ)` minimizing
    `(v - s·ℓ)ᵀ H (v - s·ℓ)` at fixed codes, rounded through `roundScale`. -/
def hessianLsqScale? (g : QuantGrid) (vs : Array Float) (H : Array (Array Float))
    (codes : Array Nat) (roundScale : Float → Float := fp16Round) : Option Float := Id.run do
  let n := min vs.size (min H.size codes.size)
  let mut num := 0.0
  let mut den := 0.0
  for i in [0:n] do
    let row := H[i]!
    let mut hl := 0.0
    for j in [0:n] do
      hl := hl + row[j]! * g.level codes[j]!
    num := num + vs[i]! * hl
    den := den + g.level codes[i]! * hl
  if den > 0.0 then
    let s := roundScale (num / den)
    if s != 0.0 then return some s else return none
  else
    return none

/-- Dense rotated-domain `(scale, codes)` search around the unweighted baseline `(s0, c0)`.
    Evaluates a 5-point scale neighborhood `[0.75, 0.9, 1.0, 1.15, 1.35] · s0` with 1 coordinate-descent
    sweep, finishes `densePasses` sweeps on the winner, and tests one `H`-weighted least-squares scale
    refinement. Updates are accepted only on strict `denseQuad H` decrease over `(s0, c0)`. -/
def quantizeGroupRotated (g : QuantGrid) (vs : Array Float) (H : Array (Array Float))
    (s0 : Float) (c0 : Array Nat) (densePasses : Nat := 2)
    (roundScale : Float → Float := fp16Round) : Float × Array Nat := Id.run do
  if s0 == 0.0 || densePasses == 0 then
    return (s0, c0)
  let mut bestS := s0
  let mut bestC := c0
  let mut bestQ := denseQuad H (deltaVec g vs s0 c0)
  for mult in [0.75, 0.9, 1.0, 1.15, 1.35] do
    let sc := if mult == 1.0 then s0 else roundScale (s0 * mult)
    if sc != 0.0 then
      let initC := if sc == s0 then c0 else g.codesFor vs sc
      let cc := refineCodesDense g vs H sc initC 1
      let qc := denseQuad H (deltaVec g vs sc cc)
      if qc < bestQ then
        bestS := sc
        bestC := cc
        bestQ := qc
  if densePasses > 1 then
    let cc2 := refineCodesDense g vs H bestS bestC (densePasses - 1)
    let qc2 := denseQuad H (deltaVec g vs bestS cc2)
    if qc2 < bestQ then
      bestC := cc2
      bestQ := qc2
  if let some sl := hessianLsqScale? g vs H bestC roundScale then
    if sl != bestS then
      let cl := refineCodesDense g vs H sl bestC densePasses
      let ql := denseQuad H (deltaVec g vs sl cl)
      if ql < bestQ then
        bestS := sl
        bestC := cl
        bestQ := ql
  return (bestS, bestC)

/-! ## Super-tile packing with an explicit per-group encoder -/

/-- Assemble a `PackedTile` from a `(scale, codes)` function over `(row, colGroup)`.
    Produces exactly `(rows/64)·(cols/64)·superTileTotalBytes` bytes. -/
def packTileWith? (fmt : TileFmt) (rows cols : Nat) (hadBlock : Nat)
    (group : Nat → Nat → Float × Array Nat) : Option PackedTile := do
  if !superTileShapeOk rows cols then none
  let colGroups := cols / superTileCols
  let totalBytes := (rows / superTileRows) * colGroups * fmt.superTileTotalBytes
  let bytes := Id.run do
    let mut buf := ByteArray.mk (Array.replicate totalBytes (0 : UInt8))
    for r in [0:rows] do
      for cg in [0:colGroups] do
        let (s, codes) := group r cg
        let planeOff := PackedTile.groupPlaneOffset fmt cols r cg
        let pBytes := packGroup64 fmt codes
        for i in [0:pBytes.size] do
          buf := buf.set! (planeOff + i) pBytes[i]!
        buf := putU16LE buf (PackedTile.groupScaleOffset fmt cols r cg) (fp16Bits s)
    return buf
  return { fmt := fmt, rows := rows, cols := cols, hadBlock := hadBlock, bytes := bytes }

/-- Map a super-tiled `QuantFormat` onto its CPU reference `TileFmt`. -/
def tileFmtOfQuantFormat? : QuantFormat → Option TileFmt
  | .hq2Had  => some .hq2Had
  | .hq3Had  => some .hq3Had
  | .hq4Tile => some .hq4
  | .hq8Tile => some .hq8
  | _        => none

/-- Hessian-aware super-tile quantization.
    `hw` is the input-domain diagonal Hessian aligned with `w` (row-major `[rows, cols]`).
    Unrotated formats use the diagonal weighting directly; rotated formats clamp non-positive
    importance entries to `0`, short-circuit uniform/zero blocks to the unweighted baseline, and
    otherwise run `quantizeGroupRotated` over `H' = R diag(h) R` (see the module header). -/
def quantizeTileWeighted? (fmt : TileFmt) (w : Array Float) (hw : Array Float) (rows cols : Nat)
    (hadBlock : Nat := if fmt.rotated then 64 else 0) (densePasses : Nat := 2) : Option PackedTile := Id.run do
  if !superTileShapeOk rows cols || w.size != rows * cols || hw.size != rows * cols then return none
  let useHad := fmt.rotated || (fmt == .hq4 && hadBlock > 0)
  if useHad && (hadBlock < 64 || cols % hadBlock != 0 || !ModelArchSpec.isPowerOfTwo hadBlock) then return none
  if !useHad && hadBlock != 0 then return none
  let wr ← match (if useHad then fwhtBlocks? w hadBlock else some w) with
    | some v => pure v
    | none => return none
  let group (r cg : Nat) : Float × Array Nat := Id.run do
    let start := r * cols + cg * superTileGroupSize
    let vs := wr.extract start (start + superTileGroupSize)
    if !useHad then
      return quantizeGroupWeighted fmt.grid vs (hw.extract start (start + superTileGroupSize))
    else
      let (s0, c0) := fmt.grid.quantizeGroup vs fp16Round
      let blockStart := (start / hadBlock) * hadBlock
      let hRaw := hw.extract blockStart (blockStart + hadBlock)
      let hBlock := hRaw.map (fun x => if x > 0.0 then x else 0.0)
      let hSum := hBlock.foldl (fun acc x => acc + x) 0.0
      let uniform := hBlock.isEmpty || hBlock.all (fun x => x == hBlock[0]!)
      if hSum == 0.0 || uniform then
        return (s0, c0)
      match rotatedHessianGroup? hBlock (start - blockStart) superTileGroupSize with
      | none => return (s0, c0)
      | some H => return quantizeGroupRotated fmt.grid vs H s0 c0 densePasses fp16Round
  return packTileWith? fmt rows cols hadBlock group

/-- Zero-pad a row-major `[rows, cols]` matrix to `[prows, pcols]` (`prows ≥ rows`, `pcols ≥ cols`). -/
def padMatrix (w : Array Float) (rows cols prows pcols : Nat) : Array Float :=
  Array.ofFn (n := prows * pcols) fun i =>
    let r := i.val / pcols
    let c := i.val % pcols
    if r < rows && c < cols then w[r * cols + c]! else 0.0

/-- Crop a row-major `[prows, pcols]` matrix back to its leading `[rows, cols]` block. -/
def cropMatrix (w : Array Float) (pcols rows cols : Nat) : Array Float :=
  Array.ofFn (n := rows * cols) fun i => w[(i.val / cols) * pcols + i.val % cols]!

/-- Super-tile payload for an arbitrary true shape `[rows, cols]`: weights are zero-padded to
    `[padTo64 rows, padTo64 cols]` (padding carries zero importance) and packed with
    `quantizeTileWeighted?`, giving exactly `QuantFormat.tiledBytes rows cols` bytes. Rotated
    formats still require `hadBlock ∣ cols`, so their padding is always empty. -/
def quantizeTilePadded? (fmt : TileFmt) (w hw : Array Float) (rows cols : Nat)
    (hadBlock : Nat := if fmt.rotated then 64 else 0) : Option PackedTile :=
  if rows == 0 || cols == 0 || w.size != rows * cols || hw.size != rows * cols then none
  else
    let pr := QuantFormat.padTo64 rows
    let pc := QuantFormat.padTo64 cols
    let useHad := fmt.rotated || (fmt == .hq4 && hadBlock > 0)
    if useHad && pc != cols then none
    else quantizeTileWeighted? fmt (padMatrix w rows cols pr pc) (padMatrix hw rows cols pr pc)
      pr pc hadBlock

/-! ## Scalar (`bf16` / `f32`) payloads -/

/-- Round-to-nearest encode of a finite `Float` to bfloat16 bits (the high 16 bits of binary32). -/
def bf16Bits (x : Float) : UInt16 :=
  if x != x then
    0x7FC0
  else
    let sign : UInt16 := if x < 0.0 then 0x8000 else 0
    let a := Float.abs x
    if a == 0.0 then
      sign
    else if a ≥ 3.3895313892515355e38 then
      sign ||| 0x7F80
    else
      let (_, e) := a.frExp
      let ex := e - 1
      if ex < -126 then
        let k := (Float.scaleB a 133).round
        if k ≥ 128.0 then sign ||| 0x0080 else sign ||| UInt16.ofNat k.toUInt64.toNat
      else
        let frac := (Float.scaleB a (-ex) - 1.0) * 128.0
        let mant := frac.round.toUInt64.toNat
        let (ex', mant') := if mant ≥ 128 then (ex + 1, 0) else (ex, mant)
        if ex' > 127 then
          sign ||| 0x7F80
        else
          sign ||| (UInt16.ofNat (ex' + 127).toNat <<< 7) ||| UInt16.ofNat mant'

/-- Round-to-nearest encode of a finite `Float` to IEEE-754 binary32 bits. -/
def f32Bits (x : Float) : UInt32 :=
  if x != x then
    0x7FC00000
  else
    let sign : UInt32 := if x < 0.0 then 0x80000000 else 0
    let a := Float.abs x
    if a == 0.0 then
      sign
    else if a ≥ 3.4028235677973366e38 then
      sign ||| 0x7F800000
    else
      let (_, e) := a.frExp
      let ex := e - 1
      if ex < -126 then
        let k := (Float.scaleB a 149).round
        if k ≥ 8388608.0 then sign ||| 0x00800000 else sign ||| UInt32.ofNat k.toUInt64.toNat
      else
        let frac := (Float.scaleB a (-ex) - 1.0) * 8388608.0
        let mant := frac.round.toUInt64.toNat
        let (ex', mant') := if mant ≥ 8388608 then (ex + 1, 0) else (ex, mant)
        if ex' > 127 then
          sign ||| 0x7F800000
        else
          sign ||| (UInt32.ofNat (ex' + 127).toNat <<< 23) ||| UInt32.ofNat mant'

/-- Row-major bfloat16 payload padded to 128 bytes (matches `QuantFormat.bf16.tiledBytes`). -/
def packBf16Payload? (w : Array Float) (rows cols : Nat) : Option ByteArray := Id.run do
  if rows == 0 || cols == 0 || w.size != rows * cols then return none
  let total := QuantFormat.bf16.tiledBytes rows cols
  let mut buf := ByteArray.mk (Array.replicate total (0 : UInt8))
  for i in [0:w.size] do
    buf := putU16LE buf (i * 2) (bf16Bits w[i]!)
  return some buf

/-- Row-major binary32 payload padded to 128 bytes (matches `QuantFormat.f32.tiledBytes`). -/
def packF32Payload? (w : Array Float) (rows cols : Nat) : Option ByteArray := Id.run do
  if rows == 0 || cols == 0 || w.size != rows * cols then return none
  let total := QuantFormat.f32.tiledBytes rows cols
  let mut buf := ByteArray.mk (Array.replicate total (0 : UInt8))
  for i in [0:w.size] do
    buf := putU32LE buf (i * 4) (f32Bits w[i]!)
  return some buf

/-! ## `HQ_PAGE` Engram payloads -/

/-- Pack `rows` Engram rows of `HqPage.embedDim` floats into 4096-byte `HQ_PAGE` pages.
    Matches `QuantFormat.hqPage4K.tiledBytes rows cols` byte-for-byte. -/
def packHqPagePayload? (w : Array Float) (rows cols : Nat) : Option ByteArray := Id.run do
  if rows == 0 || cols != HqPage.embedDim || w.size != rows * cols then return none
  let pages := (rows + HqPage.rowsPerPage - 1) / HqPage.rowsPerPage
  let mut out : ByteArray := ByteArray.emptyWithCapacity (pages * HqPage.pageBytes)
  for p in [0:pages] do
    let lo := p * HqPage.rowsPerPage
    let hi := min rows (lo + HqPage.rowsPerPage)
    let mut pageRows : Array (Array Float) := Array.mkEmpty (hi - lo)
    for r in [lo:hi] do
      pageRows := pageRows.push (w.extract (r * cols) (r * cols + cols))
    match HqPage.build? p pageRows with
    | none => return none
    | some bytes => out := out ++ bytes
  if out.size != QuantFormat.hqPage4K.tiledBytes rows cols then return none
  return some out

/-! ## Pack plan (JSON) -/

/-- One pack-plan entry: which `safetensors` tensor feeds which `.linfer` tensor. -/
structure PackPlanEntry where
  src      : String
  name     : String
  layerIdx : Nat
  fmt      : QuantFormat
  hadBlock : Nat
  rows     : Nat
  cols     : Nat
  /-- Index of the importance-matrix block to use for merged 3-D (MoE) source tensors, whose GGUF
      `imatrix` entry carries one block per expert. `none` requires a single-block entry. -/
  expert   : Option Nat := none
  deriving Repr, Inhabited

/-- Canonical `QuantFormat` names accepted in pack plans. -/
def quantFormatOfName? : String → Option QuantFormat
  | "hq2Had"   => some .hq2Had
  | "hq3Had"   => some .hq3Had
  | "hq4Tile"  => some .hq4Tile
  | "hq8Tile"  => some .hq8Tile
  | "hqPage4K" => some .hqPage4K
  | "bf16"     => some .bf16
  | "f32"      => some .f32
  | _          => none

/-- Canonical pack-plan name of a `QuantFormat` (inverse of `quantFormatOfName?`). -/
def quantFormatName : QuantFormat → String
  | .hq2Had   => "hq2Had"
  | .hq3Had   => "hq3Had"
  | .hq4Tile  => "hq4Tile"
  | .hq8Tile  => "hq8Tile"
  | .hqPage4K => "hqPage4K"
  | .bf16     => "bf16"
  | .f32      => "f32"

private def planField? (v : JVal) (k : String) : Except String JVal :=
  match JVal.field? v k with
  | some x => .ok x
  | none => .error s!"pack plan: entry is missing `{k}`"

private def planNat? (v : JVal) (k : String) : Except String Nat := do
  let x ← planField? v k
  match JVal.natOf? x with
  | some n => .ok n
  | none => .error s!"pack plan: `{k}` must be a non-negative integer"

private def planStr? (v : JVal) (k : String) : Except String String := do
  let x ← planField? v k
  match JVal.strOf? x with
  | some s => .ok s
  | none => .error s!"pack plan: `{k}` must be a string"

/-- Parse a pack plan: `{"tensors":[{"src","name","layer","fmt","rows","cols","hadBlock"}]}`.
    `hadBlock` defaults to `0` and is required to be explicit for rotated formats. -/
def parsePackPlan (s : String) : Except String (Array PackPlanEntry) := do
  let jv ← parseJson s
  let arr ←
    match ((JVal.field? jv "tensors").bind JVal.arrOf?) with
    | some xs => .ok xs
    | none => .error "pack plan: missing `tensors` array"
  let entries ← arr.mapM fun v => do
    let src ← planStr? v "src"
    let name ← planStr? v "name"
    let layerIdx ← planNat? v "layer"
    let fmtName ← planStr? v "fmt"
    let fmt ←
      match quantFormatOfName? fmtName with
      | some f => .ok f
      | none => .error s!"pack plan: unknown fmt `{fmtName}`"
    let rows ← planNat? v "rows"
    let cols ← planNat? v "cols"
    let hadBlock :=
      match ((JVal.field? v "hadBlock").bind JVal.natOf?) with
      | some n => n
      | none => 0
    let expert ←
      match (JVal.field? v "expert") with
      | none => .ok (none : Option Nat)
      | some jv =>
        match JVal.natOf? jv with
        | some k => .ok (some k)
        | none => .error s!"pack plan: tensor `{name}` has a non-integer `expert`"
    if isHadamardRotatedQuant fmt && hadBlock == 0 then
      .error s!"pack plan: rotated fmt `{fmtName}` for `{name}` requires an explicit `hadBlock`"
    .ok { src := src, name := name, layerIdx := layerIdx, fmt := fmt, hadBlock := hadBlock,
          rows := rows, cols := cols, expert := expert }
  if !nodupStringBool (entries.toList.map (·.name)) then
    .error "pack plan: duplicate tensor names"
  if !nodupStringBool (entries.toList.map (·.src)) then
    .error "pack plan: duplicate source tensors"
  .ok entries

/-! ## `.linfer` layout planning -/

/-- Geometry of one `.linfer` tensor; payload bytes are generated during emission. -/
structure PackLayoutEntry where
  name     : String
  layerIdx : Nat
  fmt      : QuantFormat
  hadBlock : Nat
  rows     : Nat
  cols     : Nat
  deriving Repr, Inhabited, DecidableEq

/-- Fully resolved `.linfer` layout: validated directory skeleton plus absolute payload offsets. -/
structure LinferLayout where
  manifest   : LinferManifest
  dataOffset : Nat
  totalBytes : Nat
  placements : Array (Nat × PackLayoutEntry)
  deriving Inhabited

private structure BankDraft where
  firstLayer : Nat
  lastLayer  : Nat
  totalBytes : Nat
  residency  : BankResidency
  entries    : Array (Nat × PackLayoutEntry)
  deriving Inhabited

/-- Validate every planned tensor against the `.linfer` invariants. -/
def layoutEntryOk (e : PackLayoutEntry) : Bool :=
  validTensorNameBool e.name &&
  decide (0 < e.rows) &&
  decide (0 < e.cols) &&
  decide (0 < e.fmt.tiledBytes e.rows e.cols) &&
  (if isHadamardRotatedQuant e.fmt then
     ModelArchSpec.isPowerOfTwo e.hadBlock && decide (64 ≤ e.hadBlock ∧ e.cols % e.hadBlock == 0)
   else if allowsOptionalHadamardQuant e.fmt then
     decide (e.hadBlock == 0) ||
       (ModelArchSpec.isPowerOfTwo e.hadBlock && decide (64 ≤ e.hadBlock ∧ e.cols % e.hadBlock == 0))
   else
     decide (e.hadBlock == 0))

/-- Assign tensors to 4096-byte-aligned VA banks and resolve the `.linfer` directory.
    Banks are filled in `(layerIdx, name)` order, capped by `target.vaWindowBytes`
    (and `2^31` on 32-bit targets), and switch to `.pagedOdirectRing` once the pinned budget is
    exhausted. Fails closed if the resulting manifest does not pass `checkLinferManifestBool`. -/
def planLinferLayout? (target : TargetProfile) (entries : Array PackLayoutEntry) :
    Option LinferLayout := Id.run do
  if entries.isEmpty then return none
  if target.directIoPageBytes == 0 || target.tileAlignBytes == 0 then return none
  let mut seen : Array String := #[]
  for e in entries do
    if !layoutEntryOk e then return none
    if seen.contains e.name then return none
    seen := seen.push e.name
  let sorted := entries.qsort fun a b =>
    if a.layerIdx != b.layerIdx then a.layerIdx < b.layerIdx else a.name < b.name
  let bankCap :=
    if target.pointerBits ≤ 32 then min target.vaWindowBytes 2147483647 else target.vaWindowBytes
  if bankCap == 0 then return none

  -- Phase 1: partition tensors into banks (in-bank offsets only).
  let mut drafts : Array BankDraft := #[]
  let mut curOpen := false
  let mut curFirst : Nat := 0
  let mut curLast : Nat := 0
  let mut curUsed : Nat := 0
  let mut curEntries : Array (Nat × PackLayoutEntry) := #[]
  let mut pinnedSoFar : Nat := 0
  for e in sorted do
    let byteLen := e.fmt.tiledBytes e.rows e.cols
    let start := alignUp curUsed target.tileAlignBytes
    if curOpen && (start + byteLen > bankCap || e.layerIdx < curFirst) then
      let total := alignUp curUsed target.directIoPageBytes
      let residency : BankResidency :=
        if pinnedSoFar + total ≤ target.maxPinnedRpcmemBytes then .pinnedRpcmem else .pagedOdirectRing
      match residency with
      | .pinnedRpcmem => pinnedSoFar := pinnedSoFar + total
      | .pagedOdirectRing => pure ()
      drafts := drafts.push { firstLayer := curFirst, lastLayer := curLast, totalBytes := total,
                              residency := residency, entries := curEntries }
      curOpen := false
      curUsed := 0
      curEntries := #[]
    let start := alignUp curUsed target.tileAlignBytes
    if !curOpen then
      curFirst := e.layerIdx
      curOpen := true
    if start + byteLen > bankCap then return none
    curLast := max curLast e.layerIdx
    curEntries := curEntries.push (start, e)
    curUsed := start + byteLen
  if curOpen then
    let total := alignUp curUsed target.directIoPageBytes
    let residency : BankResidency :=
      if pinnedSoFar + total ≤ target.maxPinnedRpcmemBytes then .pinnedRpcmem else .pagedOdirectRing
    drafts := drafts.push { firstLayer := curFirst, lastLayer := curLast, totalBytes := total,
                            residency := residency, entries := curEntries }

  -- Phase 2: assign bank ids, host offsets, and tensor entries.
  let dirEnd := linferHeaderBytes + drafts.size * linferBankRecordBytes +
                sorted.size * linferTensorRecordBytes
  let dataOffset := alignUp dirEnd target.directIoPageBytes
  let mut banks : Array VaBank := #[]
  let mut tensors : Array LinferTensorEntry := #[]
  let mut placements : Array (Nat × PackLayoutEntry) := #[]
  let mut hostOff := dataOffset
  let mut bankId : Nat := 0
  for d in drafts do
    banks := banks.push { bankId := bankId, firstLayer := d.firstLayer, lastLayer := d.lastLayer,
                          hostFileOffset := hostOff, totalBytes := d.totalBytes,
                          residency := d.residency }
    for p in d.entries do
      let (inBank, e) := p
      tensors := tensors.push {
        name := e.name, layerIdx := e.layerIdx, fmt := e.fmt, hadBlock := e.hadBlock,
        rows := e.rows, cols := e.cols, bankId := bankId, inBankOffset := inBank,
        byteLen := e.fmt.tiledBytes e.rows e.cols, payloadCrc32 := 0 }
      placements := placements.push (hostOff + inBank, e)
    hostOff := hostOff + d.totalBytes
    bankId := bankId + 1

  let manifest : LinferManifest := {
    flags := 0, dataOffset := dataOffset, banks := banks.toList, tensors := tensors.toList }
  if !checkLinferManifestBool target manifest then return none
  return some { manifest := manifest, dataOffset := dataOffset, totalBytes := hostOff,
                placements := placements }

/-! ## Memory-bounded `.linfer` emission -/

/-- Emit a complete `.linfer` container.
    Pass 1 generates each tensor payload once and streams it into a temporary payload-region file
    (recording its CRC-32); pass 2 writes the finalized directory and copies the payload region.
    Peak memory is bounded by the largest single tensor payload. Returns the finalized manifest. -/
def emitLinferFile (target : TargetProfile) (path : System.FilePath) (layout : LinferLayout)
    (gen : PackLayoutEntry → IO ByteArray) : IO LinferManifest := do
  let tmpPath : System.FilePath := path.toString ++ ".payloads.tmp"
  let zeros : ByteArray := ByteArray.mk (Array.replicate 65536 (0 : UInt8))
  let crcsRef ← IO.mkRef (#[] : Array UInt32)
  let regionBytes := layout.totalBytes - layout.dataOffset
  IO.FS.withFile tmpPath .write fun h => do
    let mut cursor : Nat := 0
    for p in layout.placements do
      let (absOff, e) := p
      let rel := absOff - layout.dataOffset
      let bytes ← gen e
      let expected := e.fmt.tiledBytes e.rows e.cols
      if bytes.size != expected then
        throw (IO.userError
          s!"linfer-pack: `{e.name}` payload is {bytes.size} B but the format requires {expected} B")
      if rel < cursor then
        throw (IO.userError s!"linfer-pack: `{e.name}` placement at {rel} B overlaps cursor {cursor} B")
      while cursor < rel do
        let chunk := min (rel - cursor) zeros.size
        h.write (zeros.extract 0 chunk)
        cursor := cursor + chunk
      h.write bytes
      cursor := cursor + bytes.size
      crcsRef.modify (·.push (crc32Slice bytes 0 bytes.size))
    while cursor < regionBytes do
      let chunk := min (regionBytes - cursor) zeros.size
      h.write (zeros.extract 0 chunk)
      cursor := cursor + chunk
    h.flush
  let crcs ← crcsRef.get
  let entries := layout.manifest.tensors
  if crcs.size != entries.length then
    throw (IO.userError
      s!"linfer-pack: recorded {crcs.size} payload CRCs for {entries.length} directory entries")
  let mut updated : List LinferTensorEntry := []
  let mut idx : Nat := 0
  for t in entries do
    updated := updated ++ [{ t with payloadCrc32 := crcs[idx]! }]
    idx := idx + 1
  let manifest : LinferManifest := { layout.manifest with tensors := updated }
  if !checkLinferManifestBool target manifest then
    throw (IO.userError "linfer-pack: finalized manifest failed validation")
  let dir ←
    match encodeLinferDirectory? manifest with
    | some d => pure d
    | none => throw (IO.userError "linfer-pack: directory encoding failed")
  IO.FS.withFile path .write fun out => do
    out.write dir
    let mut cursor := dir.size
    while cursor < layout.dataOffset do
      let chunk := min (layout.dataOffset - cursor) zeros.size
      out.write (zeros.extract 0 chunk)
      cursor := cursor + chunk
    IO.FS.withFile tmpPath .read fun inp => do
      let mut eof := false
      while !eof do
        let chunk ← inp.read (1048576 : USize)
        if chunk.isEmpty then
          eof := true
        else
          out.write chunk
    out.flush
  IO.FS.removeFile tmpPath
  return manifest

end LeanInfer.Packer
