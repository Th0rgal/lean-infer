import LeanInfer.Contracts.DeltaNet

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for chunked WY Gated DeltaNet

One head of width `d` stores `S ∈ ℝ^{d×d}` row-major.

```
S_t = decay_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_tᵀ
o_t = S_t q_t
```

`evalDeltaNetRecurrent` applies that one token at a time. `evalDeltaNetChunked` applies the same
update as one WY product per chunk of `chunkSize` (`I - V T Vᵀ`, with the intra-chunk decay folded
into `T`) and carries the chunk-end state into the next chunk. `evalDeltaNetTree` restarts token
`i` from the state written by `treeParentIdx[i]` when `treeParentIdx[i] < i`, and from the state
carried into the chunk when `treeParentIdx[i] = i` (a sequential token, whose parent is itself).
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

/-- One gated step. `none` unless `S` is `d*d` and `q`, `k`, `v` are length `d`. -/
def deltaStep? (s : Array Float) (tok : DeltaTok) (d : Nat) : Option (Array Float × Array Float) :=
  if s.size != d * d || tok.q.size != d || tok.k.size != d || tok.v.size != d || tok.decay == 0.0 then
    none
  else
    let sk := dMatVec s tok.k d
    let u := dSub tok.v sk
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

/-- `Q = I - V T Vᵀ` for one WY chunk.
    `T` is upper triangular with `Tⱼⱼ = betaⱼ / decayⱼ` and
    `Tᵢⱼ = -(betaⱼ / decayⱼ) Σₖ<ⱼ Tᵢₖ (kₖ · kⱼ)`. -/
def wyFactor (ks : Array (Array Float)) (gammas : Array Float) (d : Nat) : Array Float := Id.run do
  let c := ks.size
  let mut t : Array (Array Float) := Array.replicate c (Array.replicate c 0.0)
  for j in [0:c] do
    let mut col := t
    for r in [0:j] do
      let mut acc := 0.0
      for k in [0:j] do
        acc := acc + col[r]![k]! * dDot ks[k]! ks[j]!
      let row := col[r]!.set! j (-gammas[j]! * acc)
      col := col.set! r row
    let diag := col[j]!.set! j gammas[j]!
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
    `S = (Π decay) S₀ Q + Σⱼ βⱼ vⱼ kⱼᵀ · tailⱼ`, where `tailⱼ` is the WY factor of the suffix. -/
def wyStateAt (s0 : Array Float) (chunk : Array DeltaTok) (t d : Nat) : Array Float := Id.run do
  let mut ks : Array (Array Float) := #[]
  let mut gammas : Array Float := #[]
  let mut scale := 1.0
  for i in [0:t + 1] do
    let tok := chunk[i]!
    ks := ks.push tok.k
    gammas := gammas.push (tok.beta / tok.decay)
    scale := scale * tok.decay
  let mut s := dMatMul s0 (dScale scale (wyFactor ks gammas d)) d
  for j in [0:t + 1] do
    let tok := chunk[j]!
    let a := dOuter tok.beta tok.v tok.k d
    if j == t then
      s := dAdd s a
    else
      let mut ksTail : Array (Array Float) := #[]
      let mut gTail : Array Float := #[]
      let mut stail := 1.0
      for i in [j + 1:t + 1] do
        let tokI := chunk[i]!
        ksTail := ksTail.push tokI.k
        gTail := gTail.push (tokI.beta / tokI.decay)
        stail := stail * tokI.decay
      s := dAdd s (dMatMul a (dScale stail (wyFactor ksTail gTail d)) d)
  return s

/-- One WY chunk. Returns the state after the last token and one output per token. -/
def evalWyChunk? (s0 : Array Float) (chunk : Array DeltaTok) (d : Nat) :
    Option (Array Float × Array (Array Float)) := do
  if chunk.isEmpty || s0.size != d * d then
    none
  else if chunk.any fun tok => tok.q.size != d || tok.k.size != d || tok.v.size != d || tok.decay == 0.0 then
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

/-- Four tokens, `d = 2`. Decays are non-zero dyadics, so the WY form is defined. -/
def deltaRefToks : Array DeltaTok :=
  #[ { q := #[1.0, 0.0], k := #[0.5, 0.0], v := #[1.0, 0.0], decay := 0.5, beta := 0.5 }
   , { q := #[0.0, 1.0], k := #[0.0, 0.5], v := #[0.0, 1.0], decay := 0.5, beta := 0.5 }
   , { q := #[1.0, 1.0], k := #[0.25, 0.25], v := #[1.0, -1.0], decay := 1.0, beta := 0.25 }
   , { q := #[0.5, -0.5], k := #[0.5, -0.25], v := #[0.0, 0.5], decay := 0.5, beta := 0.5 } ]

/-- Sequential parents: each token reads the state just written (`treeParentIdx[i] = i`). -/
def deltaRefSeqParents : List Nat := [0, 1, 2, 3]

/-- MTP branch: tokens 1 and 3 both fork from the state written by token 0. -/
def deltaRefBranchParents : List Nat := [0, 0, 1, 0]

def deltaNetAgrees : Bool :=
  match evalDeltaNetRecurrent? deltaRefToks 2,
      evalDeltaNetChunked? deltaRefToks 2 4,
      evalDeltaNetTree? deltaRefToks deltaRefSeqParents 2 with
  | some rec, some chunked, some tree =>
    maxAbsDiffRows rec chunked < 1e-5 && maxAbsDiffRows rec tree < 1e-5
  | _, _, _ => false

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

end LeanInfer.Cpu
