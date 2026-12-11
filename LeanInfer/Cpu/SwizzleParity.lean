import LeanInfer.Pack.SwizzleMath
import LeanInfer.Cpu.TileRef

/-!
# `LeanInfer.Cpu.SwizzleParity` — executable CPU check of the HMX `4 x 32x32` crouton schedule

`LeanInfer.Proofs.SwizzleProofs` proves `LeanInfer.Spec.TileSwizzleEquiv` (`hmxFourSubtileRowDot =
superTileRowDot` for every row `r : Fin 64`) in the pure integer model of
`LeanInfer.Pack.SwizzleMath`. This module is the *executable* counterpart on the CPU reference:

* schedule parity over several `(colTiles, rowTile)` shapes and over a full
  `[64 * rowTiles, 64 * colTiles]` GEMV, for **all 64 rows** of every row tile;
* the same parity on codes **decoded from real packed `HQ4` bit-plane bytes**, so the check is tied
  to the on-disk / VTCM layout and not only to synthetic functions;
* a **negative control** (vertical sub-tile half swapped) that must *not* match the row-major
  reference, so the parity check cannot pass vacuously.

Scope: this is exact integer schedule parity on the CPU reference. It is **not** the deferred Wave 2
one-layer `hexagon-sim` / CPU / BF16 cosine gate (`>= 0.9995`), which needs real Qwen4 weights and a
Hexagon simulator.
-/

namespace LeanInfer.Cpu

open LeanInfer.Pack (multiSuperTileGemvHmx multiSuperTileGemvRef superTileRowDot
  hmxFourSubtileRowDot hmxSubtile32x32CroutonRow packHq4Group64 unpackHq4Group64
  packHq3Group64 unpackHq3Group64 packHq2Group64 unpackHq2Group64)

/-- Deterministic splitmix-style 64-bit mix, so every check below is bit-reproducible. -/
private def mix64 (seed i : UInt64) : UInt64 :=
  let z : UInt64 := seed + i * 0x9E3779B97F4A7C15
  let z : UInt64 := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z : UInt64 := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

/-- Reproducible integer in the inclusive range `[lo, hi]`. -/
private def intNoise (seed : UInt64) (i : Nat) (lo hi : Int) : Int :=
  lo + Int.ofNat ((mix64 seed (UInt64.ofNat i)).toNat % (hi - lo + 1).toNat)

/-- `HQ4`-range signed levels (`[-8, 7]`) for `colTiles` column super-tiles of row tile `rb`. -/
private def levelFn (colTiles rb : Nat) (seed : UInt64) : Nat → Fin colTiles → Fin 64 → Fin 64 → Int :=
  fun _ cg r c => intNoise seed (rb * 65536 + cg.val * 4096 + r.val * 64 + c.val) (-8) 7

/-- Positive integer row scales in `[1, 16]`. -/
private def scaleFn (colTiles rb : Nat) (seed : UInt64) : Nat → Fin colTiles → Fin 64 → Int :=
  fun _ cg r => intNoise (seed + 1) (rb * 65536 + cg.val * 4096 + r.val) 1 16

/-- Signed integer activations in `[-8, 7]`. -/
private def xFn (colTiles : Nat) (seed : UInt64) : Fin colTiles → Fin 64 → Int :=
  fun cg c => intNoise (seed + 2) (cg.val * 64 + c.val) (-8) 7

/-- Deliberately wrong HMX schedule: the vertical sub-tile half is swapped (`qr -> 1 - qr`), so the
    accumulation reads the wrong `32` rows of the super-tile. Must disagree with the reference. -/
private def brokenFourSubtileRowDot (level : Fin 64 → Fin 64 → Int) (scale : Fin 64 → Int)
    (x : Fin 64 → Int) (r : Fin 64) : Int :=
  let qr : Fin 2 := if r.val / 32 = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩
  let lr : Fin 32 := ⟨r.val % 32, Nat.mod_lt _ (by decide)⟩
  let left32 := hmxSubtile32x32CroutonRow level x qr ⟨0, by decide⟩ lr
  let right32 := hmxSubtile32x32CroutonRow level x qr ⟨1, by decide⟩ lr
  scale r * left32 + scale r * right32

private def checkP (name : String) (ok : Bool) (detail : String := "") : IO Bool := do
  IO.println s!"[linfer-cpu-test] {if ok then "ok  " else "FAIL"} {name}{if detail.isEmpty then "" else " — " ++ detail}"
  return ok

/-- Number of rows whose HMX-scheduled result differs from the row-major reference, plus `max|Δ|`. -/
private def rowStats (pairs : Array (Int × Int)) : Nat × Nat :=
  (pairs.foldl (fun acc (a, b) => if a != b then acc + 1 else acc) 0,
   pairs.foldl (fun acc (a, b) => max acc (Int.natAbs (a - b))) 0)

/-- Executable CPU counterpart of `LeanInfer.Spec.TileSwizzleEquiv`. -/
def testSwizzleScheduleParity : IO Bool := do
  let mut ok := true
  -- (1) schedule parity over several shapes, every one of the 64 rows of the row tile
  let cases : List (Nat × Nat × UInt64) := [(1, 0, 101), (2, 0, 102), (2, 1, 103), (3, 2, 104), (4, 1, 105)]
  for (colTiles, rb, seed) in cases do
    let level := levelFn colTiles rb seed
    let scale := scaleFn colTiles rb seed
    let x := xFn colTiles seed
    let pairs := Array.ofFn (n := 64) fun (r : Fin 64) =>
      (multiSuperTileGemvHmx colTiles level scale x rb r, multiSuperTileGemvRef colTiles level scale x rb r)
    let (mismatches, maxDiff) := rowStats pairs
    ok := (← checkP s!"HMX 4x32x32 crouton schedule == row-major reference (colTiles={colTiles}, rowTile={rb})"
      (mismatches == 0) s!"{mismatches}/64 rows differ, max|Δ|={maxDiff}") && ok
  -- (2) full `[64 * rowTiles, 64 * colTiles]` GEMV parity: 2 row tiles x 3 column tiles = 128 outputs
  let colTiles := 3
  let level := levelFn colTiles 0 111
  let scale := scaleFn colTiles 0 111
  let x := xFn colTiles 111
  let mut fullPairs : Array (Int × Int) := #[]
  for rb in [0:2] do
    fullPairs := fullPairs ++ Array.ofFn (n := 64) fun (r : Fin 64) =>
      (multiSuperTileGemvHmx colTiles level scale x rb r, multiSuperTileGemvRef colTiles level scale x rb r)
  let (fullMismatch, fullMaxDiff) := rowStats fullPairs
  ok := (← checkP "HMX schedule == reference for a full 128x192 GEMV (2 row tiles x 3 column tiles)"
    (fullMismatch == 0) s!"{fullMismatch}/{fullPairs.size} outputs differ, max|Δ|={fullMaxDiff}") && ok
  -- (3) same parity on codes decoded from real packed `HQ4` bit-plane bytes
  let w := gaussians 4242 (64 * 64)
  match quantizeTile? .hq4 w 64 64 with
  | none => ok := (← checkP "swizzle parity: quantize HQ4 64x64" false) && ok
  | some t =>
    let codes := t.unpackCodes
    let lvl : Fin 64 → Fin 64 → Int := fun r c => Int.ofNat (codes[r.val * 64 + c.val]!) - 8
    let scl : Fin 64 → Int := fun r => intNoise 77 r.val 1 16
    let xv : Fin 64 → Int := fun c => intNoise 78 c.val (-8) 7
    let cmin := codes.foldl (fun acc c => min acc c) 15
    let cmax := codes.foldl (fun acc c => max acc c) 0
    ok := (← checkP "decoded HQ4 codes span the signed grid (non-vacuous input)"
      (cmax > 8 && cmin < 8) s!"codes in [{cmin}, {cmax}]") && ok
    let pairs := Array.ofFn (n := 64) fun (r : Fin 64) =>
      (hmxFourSubtileRowDot lvl scl xv r, superTileRowDot lvl scl xv r)
    let (mismatches, maxDiff) := rowStats pairs
    ok := (← checkP "HMX schedule == reference on codes decoded from packed HQ4 bytes"
      (mismatches == 0) s!"{mismatches}/64 rows differ, max|Δ|={maxDiff}") && ok
    -- (4) negative control: the swapped-half schedule must NOT match the reference
    let broken := Array.ofFn (n := 64) fun (r : Fin 64) =>
      (brokenFourSubtileRowDot lvl scl xv r, superTileRowDot lvl scl xv r)
    let (brokenMismatch, _) := rowStats broken
    ok := (← checkP "negative control: swapped vertical sub-tile half must NOT match the reference"
      (brokenMismatch >= 32) s!"{brokenMismatch}/64 rows differ (parity check has teeth)") && ok
  return ok

/-- Pure-model packer/unpacker for `fmt`, as arrays (the `Fin`-indexed functions of `SwizzleMath`). -/
private def purePack (fmt : TileFmt) (codes : Array Nat) : Array Nat :=
  let f : Fin 64 → Nat := fun i => codes[i.val]!
  match fmt with
  | .hq4 => Array.ofFn (packHq4Group64 f)
  | .hq3Had => Array.ofFn (packHq3Group64 f)
  | .hq2Had => Array.ofFn (packHq2Group64 f)
  | .hq8 => #[]

private def pureUnpack (fmt : TileFmt) (bytes : Array Nat) : Array Nat :=
  match fmt with
  | .hq4 => Array.ofFn (unpackHq4Group64 (fun i : Fin 32 => bytes[i.val]!))
  | .hq3Had => Array.ofFn (unpackHq3Group64 (fun i : Fin 24 => bytes[i.val]!))
  | .hq2Had => Array.ofFn (unpackHq2Group64 (fun i : Fin 16 => bytes[i.val]!))
  | .hq8 => #[]

/-- Differential test tying the proved pure codecs of `LeanInfer.Pack.SwizzleMath` to the executable
    `TileRef.packGroup64` / `unpackGroup64` byte layout: for `HQ4`, `HQ3_HAD` and `HQ2_HAD`, over 256
    random groups per format plus the all-zero and all-max groups, the two packers emit identical
    bytes and each unpacker inverts the other's bytes. A negative control (swapped HQ4 nibbles) must
    differ. -/
def testCodecDifferential : IO Bool := do
  let mut ok := true
  for fmt in [TileFmt.hq4, .hq3Had, .hq2Had] do
    let maxCode := 2 ^ fmt.bits - 1
    let groups : List (Array Nat) :=
      [Array.replicate 64 0, Array.replicate 64 maxCode] ++
      (List.range 256).map fun g => Array.ofFn (n := 64) fun i =>
        (intNoise (UInt64.ofNat (9000 + g)) i.val 0 (Int.ofNat maxCode)).toNat
    let mut packMismatch := 0
    let mut unpackMismatch := 0
    for codes in groups do
      let refBytes := (packGroup64 fmt codes).map (·.toNat)
      let pureBytes := purePack fmt codes
      if refBytes != pureBytes then packMismatch := packMismatch + 1
      let refDecoded := unpackGroup64 fmt (ByteArray.mk (pureBytes.map UInt8.ofNat)) 0
      let pureDecoded := pureUnpack fmt refBytes
      if refDecoded != codes || pureDecoded != codes then unpackMismatch := unpackMismatch + 1
    ok := (← checkP s!"{fmt.name} pure codec == TileRef packGroup64/unpackGroup64 ({groups.length} groups)"
      (packMismatch == 0 && unpackMismatch == 0)
      s!"pack mismatches={packMismatch}, unpack mismatches={unpackMismatch}") && ok
  let codes := Array.ofFn (n := 64) fun i => i.val % 16
  let swapped := Array.ofFn (n := 32) fun i => (codes[2 * i.val + 1]! % 16) + 16 * (codes[2 * i.val]! % 16)
  ok := (← checkP "negative control: swapped-nibble HQ4 bytes must differ from TileRef"
    (swapped != (packGroup64 .hq4 codes).map (·.toNat))) && ok
  return ok

/-- Int8 quantization of one activation, matching `quant_x64` in `c/linfer_cdsp_skel.c`. -/
private def quantX (x : Float) (xs : Float) : Int :=
  let q := (x / xs).round
  if q > 127.0 then 127 else if q < -128.0 then -128 else q.toInt8.toInt

/-- HVX `vrmpy` group dot: `Σ code·x_q`, then `(dot + offset·Σ x_q)·x_scale`. -/
private def hvxGroup (codes : Array Nat) (offset : Float) (xg : Array Float) : Float :=
  let amax := xg.foldl (fun a x => max a (Float.abs x)) 0.0
  let xs := if amax == 0.0 then 1.0 else amax / 127.0
  let xq := xg.map (quantX · xs)
  let dot := (codes.zip xq).foldl (fun s (c, q) => s + (Int.ofNat c) * q) 0
  let sumx := xq.foldl (· + ·) 0
  (Float.ofInt dot + offset * Float.ofInt sumx) * xs

private def refGroup (codes : Array Nat) (offset : Float) (xg : Array Float) : Float :=
  (codes.zip xg).foldl (fun s (c, x) => s + (Float.ofNat c + offset) * x) 0.0

private def cosine (a b : Array Float) : Float :=
  let d := (a.zip b).foldl (fun s (x, y) => s + x * y) 0.0
  let na := a.foldl (fun s x => s + x * x) 0.0
  let nb := b.foldl (fun s y => s + y * y) 0.0
  d / Float.sqrt (na * nb)

/-- HQ4 fast path: `vlsrw` by 4 then `& 0x0F0F0F0F` on each little-endian word of `gp`,
    dotted against the even/odd split of `xq`. Must equal `hvxGroup` bit for bit. -/
private def hq4FastGroup (gp : Array Nat) (offset : Float) (xg : Array Float) : Float :=
  let amax := xg.foldl (fun a x => max a (Float.abs x)) 0.0
  let xs := if amax == 0.0 then 1.0 else amax / 127.0
  let xq := xg.map (quantX · xs)
  let rec words : Nat → Int
    | 0 => 0
    | n + 1 =>
      let b0 := gp[4 * n]! % 256
      let b1 := gp[4 * n + 1]! % 256
      let b2 := gp[4 * n + 2]! % 256
      let b3 := gp[4 * n + 3]! % 256
      let w := b0 + b1 * 256 + b2 * 65536 + b3 * 16777216
      let hi := (w >>> 4) &&& 0x0F0F0F0F
      let lo0 := b0 &&& 0xF
      let lo1 := b1 &&& 0xF
      let lo2 := b2 &&& 0xF
      let lo3 := b3 &&& 0xF
      let hi0 := hi &&& 0xFF
      let hi1 := (hi >>> 8) &&& 0xFF
      let hi2 := (hi >>> 16) &&& 0xFF
      let hi3 := (hi >>> 24) &&& 0xFF
      let qe i := xq[2 * i]!
      let qo i := xq[2 * i + 1]!
      let base := 4 * n
      (lo0 * qe base + hi0 * qo base) + (lo1 * qe (base + 1) + hi1 * qo (base + 1)) +
        (lo2 * qe (base + 2) + hi2 * qo (base + 2)) + (lo3 * qe (base + 3) + hi3 * qo (base + 3)) +
        words n
  let dot := words 8
  let sumx := xq.foldl (· + ·) 0
  (Float.ofInt dot + offset * Float.ofInt sumx) * xs

/-- The int8 HVX group dot must stay within cosine `0.9999` of the scalar FP32 group dot,
    and the `vlsrw >> 4 & 0x0F0F0F0F` even/odd HQ4 formula must match `hvxGroup` exactly. -/
def testHvxGemvCosine : IO Bool := do
  let mut ok := true
  for (fmt, offset) in [(TileFmt.hq4, -8.0), (.hq8, -128.0), (.hq3Had, -4.0), (.hq2Had, -1.5)] do
    let mut hvx : Array Float := #[]
    let mut ref : Array Float := #[]
    for r in List.range 32 do
      let mut a := 0.0
      let mut b := 0.0
      for cg in List.range 4 do
        let codes := Array.ofFn (n := 64) fun i =>
          (intNoise (UInt64.ofNat (7000 + r * 4 + cg)) i.val 0 (Int.ofNat (2 ^ fmt.bits - 1))).toNat
        let xg := Array.ofFn (n := 64) fun i =>
          Float.ofInt (intNoise (UInt64.ofNat (8000 + cg)) i.val (-1000) 1000) / 50.0
        let sc := 0.01 * Float.ofNat (1 + r % 7)
        a := a + sc * hvxGroup codes offset xg
        b := b + sc * refGroup codes offset xg
      hvx := hvx.push a
      ref := ref.push b
    let cs := cosine hvx ref
    ok := (← checkP s!"{fmt.name} HVX int8 group dot cosine >= 0.9999" (cs >= 0.9999)
      s!"cosine={cs}") && ok
  let mut delta := 0
  for g in List.range 64 do
    let gp := Array.ofFn (n := 32) fun i =>
      (intNoise (UInt64.ofNat (9100 + g)) i.val 0 255).toNat
    let codes := Array.ofFn (n := 64) fun i =>
      let b := gp[i.val / 2]!
      if i.val % 2 == 0 then b % 16 else b / 16
    let xg := Array.ofFn (n := 64) fun i =>
      Float.ofInt (intNoise (UInt64.ofNat (9200 + g)) i.val (-2000) 2000) / 40.0
    if hq4FastGroup gp (-8.0) xg != hvxGroup codes (-8.0) xg then delta := delta + 1
  ok := (← checkP "HQ4 vlsrw>>4 & 0x0F0F0F0F even/odd dot matches hvxGroup (Δ = 0)" (delta == 0)
    s!"Δ={delta}") && ok
  return ok

end LeanInfer.Cpu
