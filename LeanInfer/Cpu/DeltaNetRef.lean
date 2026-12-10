import LeanInfer.Contracts.DeltaNet

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for chunked WY Gated DeltaNet

One head of width `d` stores `S ∈ ℝ^{d×d}` row-major.

```
S_t = decay_t * S_{t-1} * (I - beta_t * k_t * k_tᵀ) + beta_t * v_t * k_tᵀ
    = decay_t * S_{t-1} + beta_t * (v_t - decay_t * (S_{t-1} * k_t)) * k_tᵀ
o_t = S_t q_t
```

`decay_t = 0` is a hard memory reset (`S_t = beta_t * v_t * k_tᵀ`), not a singularity.
`evalDeltaNetRecurrent` applies that one token at a time. `evalDeltaNetChunked` applies the same
update as one WY product per chunk of `chunkSize`. The transition of token `j` is
`decay_j * (I - beta_j k_j k_jᵀ)`, so `∏ decay` factors out in front of `Q = I - Kᵀ T K` with
`Tⱼⱼ = betaⱼ` and no division by `decayⱼ`. `evalDeltaNetTree` restarts token `i` from the state
written by `treeParentIdx[i]` when `treeParentIdx[i] < i`, and from the state carried into the
chunk when `treeParentIdx[i] = i` (a sequential token, whose parent is itself).
-/

/-- One token of one head: query, key, value, decay, and the delta gate `beta`. -/
structure DeltaTok where
  q : Array Float
  k : Array Float
  v : Array Float
  decay : Float
  beta : Float
  deriving Inhabited

def dMatVec (s v : Array Float) (d : Nat) : Array Float := Id.run do
  let mut out : Array Float := #[]
  for i in [0:d] do
    let mut acc := 0.0
    for j in [0:d] do
      acc := acc + s[i * d + j]! * v[j]!
    out := out.push acc
  return out

def dMatMul (a b : Array Float) (d : Nat) : Array Float := Id.run do
  let mut out : Array Float := #[]
  for i in [0:d] do
    for j in [0:d] do
      let mut acc := 0.0
      for k in [0:d] do
        acc := acc + a[i * d + k]! * b[k * d + j]!
      out := out.push acc
  return out

def dEye (d : Nat) : Array Float := Id.run do
  let mut out : Array Float := #[]
  for i in [0:d] do
    for j in [0:d] do
      out := out.push (if i == j then 1.0 else 0.0)
  return out

def dScale (s : Float) (a : Array Float) : Array Float :=
  a.map (· * s)

def dAdd (a b : Array Float) : Array Float :=
  a.zip b |>.map fun (x, y) => x + y

def dSub (a b : Array Float) : Array Float :=
  a.zip b |>.map fun (x, y) => x - y

def dDot (a b : Array Float) : Float :=
  a.zip b |>.foldl (fun acc (x, y) => acc + x * y) 0.0

def dOuter (beta : Float) (u k : Array Float) (d : Nat) : Array Float := Id.run do
  let mut out : Array Float := #[]
  for i in [0:d] do
    for j in [0:d] do
      out := out.push (beta * u[i]! * k[j]!)
  return out

/-- One gated step. `none` unless `S` is `d*d` and `q`, `k`, `v` are length `d`.
    `decay = 0` resets memory: `S' = beta * v * kᵀ`. -/
def deltaStep? (s : Array Float) (tok : DeltaTok) (d : Nat) : Option (Array Float × Array Float) :=
  if s.size != d * d || tok.q.size != d || tok.k.size != d || tok.v.size != d then
    none
  else
    let sk := dMatVec s tok.k d
    let u := dSub tok.v (dScale tok.decay sk)
    let s' := dAdd (dScale tok.decay s) (dOuter tok.beta u tok.k d)
    some (s', dMatVec s' tok.q d)

def zeroState (d : Nat) : Array Float :=
  Array.replicate (d * d) 0.0

/-- Token-by-token recurrence. State carries from token `t-1` to token `t`. -/
def evalDeltaNetRecurrent? (toks : Array DeltaTok) (d : Nat) : Option (Array (Array Float)) := do
  let mut s := zeroState d
  let mut outs : Array (Array Float) := #[]
  for tok in toks do
    let step ← deltaStep? s tok d
    s := step.1
    outs := outs.push step.2
  pure outs

/-- `Q = I - Kᵀ T K` for one WY chunk.
    `T` is upper triangular with `Tⱼⱼ = betaⱼ` and
    `Tᵣⱼ = -betaⱼ Σₖ<ⱼ Tᵣₖ (kₖ · kⱼ)`. No division by `decayⱼ`. -/
def wyFactor (ks : Array (Array Float)) (betas : Array Float) (d : Nat) : Array Float := Id.run do
  let c := ks.size
  let mut t : Array (Array Float) := Array.replicate c (Array.replicate c 0.0)
  for j in [0:c] do
    let mut col := t
    for r in [0:j] do
      let mut acc := 0.0
      for k in [0:j] do
        acc := acc + col[r]![k]! * dDot ks[k]! ks[j]!
      let row := col[r]!.set! j (-betas[j]! * acc)
      col := col.set! r row
    let diag := col[j]!.set! j betas[j]!
    t := col.set! j diag
  let mut vt : Array (Array Float) := Array.replicate d (Array.replicate c 0.0)
  for i in [0:d] do
    let mut row := vt[i]!
    for j in [0:c] do
      let mut acc := 0.0
      for k in [0:c] do
        acc := acc + ks[k]![i]! * t[k]![j]!
      row := row.set! j acc
    vt := vt.set! i row
  let mut prod := zeroState d
  for i in [0:d] do
    for j in [0:d] do
      let mut acc := 0.0
      for k in [0:c] do
        acc := acc + vt[i]![k]! * ks[k]![j]!
      prod := prod.set! (i * d + j) acc
  return dSub (dEye d) prod

/-- State after token `t` of a chunk that started at `s0`, as one WY product.
    `S = (Π decay) S₀ Q + Σⱼ (βⱼ vⱼ kⱼᵀ) (∏_{i>j} decayᵢ) Q_{>j}`, with `Tⱼⱼ = betaⱼ`. -/
def wyStateAt (s0 : Array Float) (chunk : Array DeltaTok) (t d : Nat) : Array Float := Id.run do
  let mut ks : Array (Array Float) := #[]
  let mut betas : Array Float := #[]
  let mut scale := 1.0
  for i in [0:t + 1] do
    let tok := chunk[i]!
    ks := ks.push tok.k
    betas := betas.push tok.beta
    scale := scale * tok.decay
  let mut s := dMatMul s0 (dScale scale (wyFactor ks betas d)) d
  for j in [0:t + 1] do
    let tok := chunk[j]!
    let a := dOuter tok.beta tok.v tok.k d
    if j == t then
      s := dAdd s a
    else
      let mut ksTail : Array (Array Float) := #[]
      let mut bTail : Array Float := #[]
      let mut stail := 1.0
      for i in [j + 1:t + 1] do
        let tokI := chunk[i]!
        ksTail := ksTail.push tokI.k
        bTail := bTail.push tokI.beta
        stail := stail * tokI.decay
      s := dAdd s (dMatMul a (dScale stail (wyFactor ksTail bTail d)) d)
  return s

/-- One WY chunk. Returns the state after the last token and one output per token. -/
def evalWyChunk? (s0 : Array Float) (chunk : Array DeltaTok) (d : Nat) :
    Option (Array Float × Array (Array Float)) := do
  if chunk.isEmpty || s0.size != d * d then
    none
  else if chunk.any fun tok => tok.q.size != d || tok.k.size != d || tok.v.size != d then
    none
  else
    let mut outs : Array (Array Float) := #[]
    let mut last := s0
    for t in [0:chunk.size] do
      last := wyStateAt s0 chunk t d
      outs := outs.push (dMatVec last chunk[t]!.q d)
    pure (last, outs)

/-- Same recurrence, gathered into WY chunks of `chunkSize`. The chunk-end state is the start
    state of the next chunk, so a sequential chunk list agrees with `evalDeltaNetRecurrent`. -/
def evalDeltaNetChunked? (toks : Array DeltaTok) (d chunkSize : Nat) :
    Option (Array (Array Float)) := do
  if chunkSize == 0 then
    none
  else
    let mut s := zeroState d
    let mut outs : Array (Array Float) := #[]
    let mut i := 0
    while i < toks.size do
      let n := min chunkSize (toks.size - i)
      let mut chunk : Array DeltaTok := #[]
      for j in [0:n] do
        chunk := chunk.push toks[i + j]!
      let stepped ← evalWyChunk? s chunk d
      s := stepped.1
      outs := outs ++ stepped.2
      i := i + n
    pure outs

/-- Tree recurrence.
    `treeParentIdx[i] = i` reads the state carried from token `i - 1` (or the zero state at `i = 0`).
    `treeParentIdx[i] < i` reads the state written by that earlier token (an MTP branch).
    `none` unless every parent is causal (`≤ i`) and in range. -/
def evalDeltaNetTree? (toks : Array DeltaTok) (parents : List Nat) (d : Nat) :
    Option (Array (Array Float)) := do
  if parents.length != toks.size then
    none
  else if !parents.zipIdx.all fun (p, i) => p ≤ i then
    none
  else
    let mut states : Array (Array Float) := #[]
    let mut carried := zeroState d
    let mut outs : Array (Array Float) := #[]
    for i in [0:toks.size] do
      let p := parents[i]!
      let sParent ← if p == i then pure carried else states[p]?
      let step ← deltaStep? sParent toks[i]! d
      carried := step.1
      states := states.push step.1
      outs := outs.push step.2
    pure outs

def maxAbsDiffRows (a b : Array (Array Float)) : Float := Id.run do
  let mut m := 0.0
  let n := min a.size b.size
  for i in [0:n] do
    let rowA := a[i]!
    let rowB := b[i]!
    let k := min rowA.size rowB.size
    for j in [0:k] do
      let diff := rowA[j]! - rowB[j]!
      let ad := if diff < 0.0 then -diff else diff
      if ad > m then m := ad
  return m

/-- Four tokens, `d = 2`. Includes a hard reset (`decay = 0`) and a near-zero decay (`1e-6`). -/
def deltaRefToks : Array DeltaTok :=
  #[ { q := #[1.0, 0.0], k := #[0.5, 0.0], v := #[1.0, 0.0], decay := 0.0, beta := 0.5 }
   , { q := #[0.0, 1.0], k := #[0.0, 0.5], v := #[0.0, 1.0], decay := 1e-6, beta := 0.5 }
   , { q := #[1.0, 1.0], k := #[0.25, 0.25], v := #[1.0, -1.0], decay := 1.0, beta := 0.25 }
   , { q := #[0.5, -0.5], k := #[0.5, -0.25], v := #[0.0, 0.5], decay := 0.5, beta := 0.5 } ]

/-- Second trace: the reset is in the middle, after a non-zero decay has written state. -/
def deltaRefZeroDecayToks : Array DeltaTok :=
  #[ { q := #[1.0, 0.0], k := #[0.5, 0.25], v := #[1.0, 0.5], decay := 0.5, beta := 0.5 }
   , { q := #[0.0, 1.0], k := #[0.25, 0.5], v := #[-1.0, 1.0], decay := 0.0, beta := 1.0 }
   , { q := #[1.0, 1.0], k := #[0.5, 0.0], v := #[0.5, 0.5], decay := 1e-6, beta := 0.25 }
   , { q := #[0.5, -0.5], k := #[0.0, 0.5], v := #[0.0, 1.0], decay := 0.25, beta := 0.5 } ]

/-- Sequential parents: each token reads the state just written (`treeParentIdx[i] = i`). -/
def deltaRefSeqParents : List Nat := [0, 1, 2, 3]

/-- MTP branch: tokens 1 and 3 both fork from the state written by token 0. -/
def deltaRefBranchParents : List Nat := [0, 0, 1, 0]

def deltaTraceAgrees (toks : Array DeltaTok) : Bool :=
  match evalDeltaNetRecurrent? toks 2,
      evalDeltaNetChunked? toks 2 4,
      evalDeltaNetTree? toks deltaRefSeqParents 2 with
  | some rec, some chunked, some tree =>
    maxAbsDiffRows rec chunked < 1e-5 && maxAbsDiffRows rec tree < 1e-5
  | _, _, _ => false

def deltaNetAgrees : Bool :=
  deltaTraceAgrees deltaRefToks && deltaTraceAgrees deltaRefZeroDecayToks

/-- The branch `[0, 0, 1, 0]` is accepted, and it is not the sequential trace:
    token 3 forked from token 0, so its output differs from the sequential output. -/
def deltaNetBranchDiffers : Bool :=
  match evalDeltaNetTree? deltaRefToks deltaRefSeqParents 2,
      evalDeltaNetTree? deltaRefToks deltaRefBranchParents 2 with
  | some seq, some branch =>
    branch.size == 4 && maxAbsDiffRows seq branch > 1e-5
  | _, _ => false

/-- A future parent (`treeParentIdx[1] = 2`) is refused. -/
def deltaNetFutureRefused : Bool :=
  (evalDeltaNetTree? deltaRefToks [0, 2, 1, 2] 2).isNone

def rowsFinite (rows : Array (Array Float)) : Bool :=
  rows.all fun row => row.all fun x => x == x && x != 1.0 / 0.0 && x != -1.0 / 0.0

/-- Both traces (hard reset and `decay = 1e-6`) stay finite on every form. -/
def deltaNetFinite : Bool :=
  match evalDeltaNetRecurrent? deltaRefToks 2, evalDeltaNetChunked? deltaRefToks 2 2,
      evalDeltaNetTree? deltaRefToks deltaRefSeqParents 2,
      evalDeltaNetRecurrent? deltaRefZeroDecayToks 2, evalDeltaNetChunked? deltaRefZeroDecayToks 2 2,
      evalDeltaNetTree? deltaRefZeroDecayToks deltaRefSeqParents 2 with
  | some a, some b, some c, some d, some e, some f =>
    rowsFinite a && rowsFinite b && rowsFinite c && rowsFinite d && rowsFinite e && rowsFinite f
  | _, _, _, _, _, _ => false

end LeanInfer.Cpu
