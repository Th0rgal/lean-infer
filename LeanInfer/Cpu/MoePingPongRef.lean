import LeanInfer.Contracts.VtcmMoe
import LeanInfer.Cpu.RefEval

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for the VTCM-fused MoE ping-pong

One expert is `silu(FWHT(x) · Wg) * (FWHT(x) · Wu)`, then FWHT, then `· Wd`, scaled by the
router weight and added into the residual. `evalMoeSequential` does that in list order.
`evalMoePingPong` runs the same arithmetic in the order `buildMoePingPongSchedule` computes,
so a passing differential test says the DMA overlap does not change the result. Weights are
plain `Float` matrices; the quantized HMX tile format stays in `TileRef`.
-/

/-- Gate, up, and down projections of one expert. `gate` and `up` are `interm × hidden`;
    `down` is `hidden × interm`. -/
structure MoeExpert where
  gate : Array (Array Float)
  up : Array (Array Float)
  down : Array (Array Float)
  deriving Inhabited

/-- One token: residual, router weight per expert, and the expert table. -/
structure MoeToken where
  residual : Array Float
  router : Array Float
  experts : Array MoeExpert
  deriving Inhabited

def silu (x : Float) : Float :=
  x / (1.0 + Float.exp (-x))

/-- `M · v` for a dense matrix stored row-major. Mismatched rows yield `none`. -/
def gemv? (m : Array (Array Float)) (v : Array Float) : Option (Array Float) :=
  if m.any (fun row => row.size != v.size) then
    none
  else
    some (m.map fun row =>
      row.zip v |>.foldl (fun acc (a, b) => acc + a * b) 0.0)

def scaleAccum (w : Float) (branch residual : Array Float) : Array Float :=
  residual.zip branch |>.map fun (r, b) => r + w * b

/-- Fused expert: FWHT, gate GEMM, up GEMM, SwiGLU, FWHT, down GEMM. -/
def evalExpert? (x : Array Float) (e : MoeExpert) : Option (Array Float) := do
  let xh ← fwhtNormalized? x
  let gate ← gemv? e.gate xh
  let up ← gemv? e.up xh
  if gate.size != up.size then
    none
  else
    let mixed := gate.zip up |>.map fun (g, u) => silu g * u
    let mixedH ← fwhtNormalized? mixed
    gemv? e.down mixedH

/-- Sequential top-K: experts `ids` in order, each scaled by `router[id]`. -/
def evalMoeSequential? (tok : MoeToken) (ids : List Nat) : Option (Array Float) := do
  let mut acc := tok.residual
  for id in ids do
    let e ← tok.experts[id]?
    let w ← tok.router[id]?
    let branch ← evalExpert? tok.residual e
    acc := scaleAccum w branch acc
  pure acc

/-- Same arithmetic, in the order the ping-pong schedule computes.
    `none` when the schedule is refused or an expert id is out of range. -/
def evalMoePingPong? (cfg : MoePingPongConfig) (tok : MoeToken) (ids : List Nat) :
    Option (Array Float) := do
  let steps ← buildMoePingPongSchedule cfg ids
  let mut acc := tok.residual
  for step in steps do
    match step.compute? with
    | none => pure ()
    | some id =>
      let e ← tok.experts[id]?
      let w ← tok.router[id]?
      let branch ← evalExpert? tok.residual e
      acc := scaleAccum w branch acc
  pure acc

/-- Top-K expert ids by router weight, stable on ties (lower id wins). -/
def topKIds (router : Array Float) (k : Nat) : List Nat :=
  let indexed := (List.range router.size).map fun i => (router[i]!, i)
  let sorted := indexed.mergeSort fun a b =>
    if a.1 == b.1 then a.2 ≤ b.2 else b.1 < a.1
  (sorted.take k).map Prod.snd

/-- One token of the Qwen4 MoE shape: hidden 4 (FWHT block), 4 experts, top-2.
    Hidden 2048 is the on-device shape; this oracle checks the schedule, not the GEMM tiles. -/
def moeRefToken : MoeToken :=
  let row (xs : List Float) : Array Float := xs.toArray
  let expert (g u d : List (List Float)) : MoeExpert :=
    { gate := (g.map row).toArray, up := (u.map row).toArray, down := (d.map row).toArray }
  { residual := row [1.0, 0.0, -1.0, 0.5]
    router := row [0.1, 0.7, 0.7, 0.2]
    experts := #[
      expert [[1, 0, 0, 0], [0, 1, 0, 0]] [[0, 0, 1, 0], [0, 0, 0, 1]]
        [[1, 0], [0, 1], [1, 0], [0, 1]],
      expert [[0, 1, 0, 0], [1, 0, 0, 0]] [[0, 0, 0, 1], [0, 0, 1, 0]]
        [[0, 1], [1, 0], [0, 1], [1, 0]],
      expert [[1, 1, 0, 0], [0, 0, 1, 1]] [[1, 0, 1, 0], [0, 1, 0, 1]]
        [[1, 1], [1, -1], [1, 1], [1, -1]],
      expert [[0, 0, 1, 0], [0, 1, 0, 0]] [[1, 0, 0, 0], [0, 0, 0, 1]]
        [[1, 0], [0, 0], [0, 1], [0, 0]]] }

/-- 8 MB VTCM, two 2 MB slots, top-2 of 4 experts. -/
def moeRefCfg : MoePingPongConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    slotABase := 0
    slotBBase := 2 * 1024 * 1024
    slotBytes := 2 * 1024 * 1024
    actScratchBase := 4 * 1024 * 1024
    actScratchBytes := 4 * 1024 * 1024
    numExperts := 4
    topK := 2
    maxBatchTokens := 1
    expertWeightBytes := 128 }

/-- Sequential top-K and the ping-pong schedule agree to the last bit. -/
def moePingPongDiffers : Bool :=
  let ids := topKIds moeRefToken.router moeRefCfg.topK
  match evalMoeSequential? moeRefToken ids, evalMoePingPong? moeRefCfg moeRefToken ids with
  | some a, some b => a != b
  | _, _ => true

end LeanInfer.Cpu
