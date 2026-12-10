import LeanInfer.Contracts.QsaFlash

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for block-4 causal QSA FlashAttention

One query head and its KV head. Leading `ropeDim` pairs are rotated, then both Q and K are
RMS-normalized. Scores are `q · k / sqrt(headDim)`, masked by the causal MTP tree, and mixed
with online softmax. The sigmoid output gate scales the mixed value.

`evalQsaDense?` is an independent two-pass softmax: it stores every visible `(score, v)` pair,
then rescales from the row max. `evalQsaOnlineFlash?` keeps a running `(m, l, acc)` and consumes
the selected keys four at a time. An unselected KV block is never read. A non-causal mask is
`none`. Keys before the new-token tile are cached history and stay visible.
-/

/-- One token: query, key, value, and the pre-sigmoid output-gate logit. -/
structure QsaTok where
  q : Array Float
  k : Array Float
  v : Array Float
  gate : Float
  deriving Inhabited

def qsaDot (a b : Array Float) : Float :=
  a.zip b |>.foldl (fun acc (x, y) => acc + x * y) 0.0

def qsaScale (s : Float) (a : Array Float) : Array Float :=
  a.map (· * s)

def qsaAdd (a b : Array Float) : Array Float :=
  a.zip b |>.map fun (x, y) => x + y

/-- Rotate pairs `(x, y)` of the leading `ropeDim` dims by `(cos, sin)`. The tail is copied. -/
def applyRope (x cos sin : Array Float) (ropeDim : Nat) : Array Float := Id.run do
  let mut out : Array Float := #[]
  let pairs := ropeDim / 2
  for i in [0:pairs] do
    let x0 := x[2 * i]!
    let x1 := x[2 * i + 1]!
    let c := cos[i]!
    let s := sin[i]!
    out := out.push (x0 * c - x1 * s)
    out := out.push (x0 * s + x1 * c)
  for i in [ropeDim:x.size] do
    out := out.push x[i]!
  return out

def rmsNorm (x : Array Float) (eps : Float) : Array Float :=
  let meanSq := qsaDot x x / Float.ofNat x.size
  let inv := 1.0 / Float.sqrt (meanSq + eps)
  qsaScale inv x

def sigmoid (x : Float) : Float :=
  1.0 / (1.0 + Float.exp (-x))

/-- Online-softmax state: running max, running sum of `exp(s - m)`, and the mixed value. -/
structure OnlineState where
  m : Float
  l : Float
  acc : Array Float
  deriving Inhabited

def onlineInit (d : Nat) : OnlineState :=
  { m := -1e30, l := 0.0, acc := Array.replicate d 0.0 }

/-- Fold one visible score into the running state. `Float.exp` of a non-positive argument. -/
def onlineAbsorb (st : OnlineState) (score : Float) (v : Array Float) : OnlineState :=
  let m' := if score > st.m then score else st.m
  let alpha := Float.exp (st.m - m')
  let p := Float.exp (score - m')
  { m := m'
    l := st.l * alpha + p
    acc := qsaAdd (qsaScale alpha st.acc) (qsaScale p v) }

def onlineFinish (st : OnlineState) (gate : Float) : Array Float :=
  if st.l == 0.0 then
    Array.replicate st.acc.size 0.0
  else
    qsaScale (sigmoid gate / st.l) st.acc

def qsaTokOk (tok : QsaTok) (d ropeDim : Nat) : Bool :=
  tok.q.size == d && tok.k.size == d && tok.v.size == d && ropeDim ≤ d && ropeDim % 2 == 0

/-- Causal: diagonal visible, no query sees a later key, rectangular `n × n`. -/
def maskIsCausal (mask : List (List Bool)) (n : Nat) : Bool :=
  mask.length == n && mask.all (fun row => row.length == n) &&
    mask.zipIdx.all fun (row, i) =>
      row.zipIdx.all fun (vis, j) => (j > i → !vis) && (i == j → vis)

/-- Selected KV positions, four per block, dropping any index past the cache. -/
def activePositions (blocks : List Nat) (kvLen : Nat) : List Nat :=
  blocks.flatMap fun b => (List.range 4).map (fun t => b * 4 + t) |>.filter (· < kvLen)

/-- A cached history key (`p < kvSeqLen`) is visible. A key in the new-token tile is gated by
    the MTP mask at column `p - kvSeqLen`. Out of range is hidden. -/
def qsaVisible (mask : List (List Bool)) (kvSeqLen i p : Nat) : Bool :=
  if p < kvSeqLen then
    true
  else
    match mask[i]? with
    | some row =>
      match row[p - kvSeqLen]? with
      | some vis => vis
      | none => false
    | none => false

def qsaInputsOk (queries keys values : Array QsaTok) (mask : List (List Bool))
    (cos sin : Array Float) (d ropeDim : Nat) : Bool :=
  let n := queries.size
  keys.size ≥ n && values.size == keys.size && maskIsCausal mask n &&
    queries.all (fun t => qsaTokOk t d ropeDim) &&
    keys.all (fun t => qsaTokOk t d ropeDim) &&
    values.all (fun t => qsaTokOk t d ropeDim) &&
    cos.size * 2 ≥ ropeDim && sin.size * 2 ≥ ropeDim

/-- Independent two-pass dense softmax over the selected positions.
    Pass 1 stores every visible `(score, v)` and the row max. Pass 2 accumulates
    `exp(score - max)` and the weighted values, then scales by the sigmoid gate.
    It does not call `onlineInit`, `onlineAbsorb`, or `onlineFinish`. -/
def evalQsaDense? (queries keys values : Array QsaTok) (cos sin : Array Float)
    (blocks : List Nat) (mask : List (List Bool)) (d ropeDim : Nat) :
    Option (Array (Array Float)) := do
  if !qsaInputsOk queries keys values mask cos sin d ropeDim then
    none
  else
    let n := queries.size
    let kvSeqLen := keys.size - n
    let scale := 1.0 / Float.sqrt (Float.ofNat d)
    let qs := queries.map fun t => rmsNorm (applyRope t.q cos sin ropeDim) 1e-6
    let ks := keys.map fun t => rmsNorm (applyRope t.k cos sin ropeDim) 1e-6
    let poss := activePositions blocks keys.size
    let mut outs : Array (Array Float) := #[]
    for i in [0:n] do
      let mut pairs : Array (Float × Array Float) := #[]
      let mut maxScore := -1e30
      for p in poss do
        if qsaVisible mask kvSeqLen i p then
          let score := scale * qsaDot qs[i]! ks[p]!
          pairs := pairs.push (score, values[p]!.v)
          if score > maxScore then
            maxScore := score
      let mut denom := 0.0
      let mut acc := Array.replicate d 0.0
      for (score, v) in pairs do
        let w := Float.exp (score - maxScore)
        denom := denom + w
        acc := qsaAdd acc (qsaScale w v)
      let out :=
        if denom == 0.0 then
          Array.replicate d 0.0
        else
          qsaScale (sigmoid queries[i]!.gate / denom) acc
      outs := outs.push out
    pure outs

/-- Same attention, but the selected keys arrive as block-4 chunks.
    `m`, `l`, and `acc` cross the block boundary; the full score row is never stored. -/
def evalQsaOnlineFlash? (queries keys values : Array QsaTok) (cos sin : Array Float)
    (blocks : List Nat) (mask : List (List Bool)) (d ropeDim : Nat) :
    Option (Array (Array Float)) := do
  if !qsaInputsOk queries keys values mask cos sin d ropeDim then
    none
  else
    let n := queries.size
    let kvSeqLen := keys.size - n
    let scale := 1.0 / Float.sqrt (Float.ofNat d)
    let qs := queries.map fun t => rmsNorm (applyRope t.q cos sin ropeDim) 1e-6
    let ks := keys.map fun t => rmsNorm (applyRope t.k cos sin ropeDim) 1e-6
    let mut outs : Array (Array Float) := #[]
    for i in [0:n] do
      let mut st := onlineInit d
      for b in blocks do
        for t in [0:4] do
          let p := b * 4 + t
          if p < keys.size && qsaVisible mask kvSeqLen i p then
            st := onlineAbsorb st (scale * qsaDot qs[i]! ks[p]!) values[p]!.v
      outs := outs.push (onlineFinish st queries[i]!.gate)
    pure outs

def qsaMaxAbsDiffRows (a b : Array (Array Float)) : Float := Id.run do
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

def qsaRowsFinite (rows : Array (Array Float)) : Bool :=
  rows.all fun row => row.all fun x => x == x && x != 1.0 / 0.0 && x != -1.0 / 0.0

/-- Four tokens, `d = 4`, RoPE on the leading pair. -/
def qsaRefToks : Array QsaTok :=
  #[ { q := #[1.0, 0.0, 0.5, 0.0], k := #[1.0, 0.0, 0.0, 0.5], v := #[1.0, 0.0, 0.0, 0.0], gate := 0.0 }
   , { q := #[0.0, 1.0, 0.0, 0.5], k := #[0.0, 1.0, 0.5, 0.0], v := #[0.0, 1.0, 0.0, 0.0], gate := 1.0 }
   , { q := #[0.5, 0.5, 1.0, 0.0], k := #[0.5, 0.0, 1.0, 0.0], v := #[0.0, 0.0, 1.0, 0.0], gate := -1.0 }
   , { q := #[0.25, -0.25, 0.0, 1.0], k := #[0.0, 0.5, 0.0, 1.0], v := #[0.0, 0.0, 0.0, 1.0], gate := 0.5 } ]

/-- Block 1 (tokens 4..7) is not selected. Its values must not move the output. -/
def qsaRefUnselected : Array QsaTok :=
  qsaRefToks.map fun t => { t with v := t.v.map (· + 10.0) }

def qsaRefCos : Array Float := #[0.6]

def qsaRefSin : Array Float := #[0.8]

/-- Sequential causal mask. -/
def qsaRefSeqMask : List (List Bool) :=
  [ [true, false, false, false]
  , [true, true, false, false]
  , [true, true, true, false]
  , [true, true, true, true] ]

/-- `M = 4` MTP tree: tokens 1 and 2 both branch from 0; token 3 continues from 2. -/
def qsaRefMtpMask : List (List Bool) :=
  [ [true, false, false, false]
  , [true, true, false, false]
  , [true, false, true, false]
  , [true, false, true, true] ]

/-- Query 0 sees key 1. -/
def qsaRefFutureMask : List (List Bool) :=
  [ [true, true, false, false]
  , [true, true, false, false]
  , [true, true, true, false]
  , [true, true, true, true] ]

def qsaRefBlocks : List Nat := [0]

def qsaTraceAgrees (mask : List (List Bool)) : Bool :=
  match evalQsaDense? qsaRefToks qsaRefToks qsaRefToks qsaRefCos qsaRefSin qsaRefBlocks mask 4 2,
      evalQsaOnlineFlash? qsaRefToks qsaRefToks qsaRefToks qsaRefCos qsaRefSin qsaRefBlocks mask 4 2 with
  | some dense, some flash =>
    qsaMaxAbsDiffRows dense flash < 1e-5 && qsaRowsFinite dense && qsaRowsFinite flash
  | _, _ => false

/-- Dense and online-softmax agree, and stay finite, on the sequential mask and the MTP tree. -/
def qsaFlashAgrees : Bool :=
  qsaTraceAgrees qsaRefSeqMask && qsaTraceAgrees qsaRefMtpMask

/-- Eight queries. The second block is present in the mask and fully hidden.
    Rewriting it does not move the output; selecting it does. -/
def qsaRefMask8 : List (List Bool) :=
  let pad := [false, false, false, false]
  qsaRefSeqMask.map (· ++ pad) ++
    [ [false, false, false, false, true, false, false, false]
    , [false, false, false, false, true, true, false, false]
    , [false, false, false, false, true, true, true, false]
    , [false, false, false, false, true, true, true, true] ]

def qsaSparsityIsolated : Bool :=
  let q := qsaRefToks ++ qsaRefToks
  let kv0 := qsaRefToks ++ qsaRefToks
  let kv1 := qsaRefToks ++ qsaRefUnselected
  match evalQsaOnlineFlash? q kv0 kv0 qsaRefCos qsaRefSin [0] qsaRefMask8 4 2,
      evalQsaOnlineFlash? q kv1 kv1 qsaRefCos qsaRefSin [0] qsaRefMask8 4 2,
      evalQsaOnlineFlash? q kv1 kv1 qsaRefCos qsaRefSin [0, 1] qsaRefMask8 4 2 with
  | some a, some b, some c =>
    qsaMaxAbsDiffRows a b == 0.0 && a.size == 8 && qsaMaxAbsDiffRows a c > 1e-5
  | _, _, _ => false

/-- A non-causal tree mask is refused by both evaluators. -/
def qsaNonCausalRefused : Bool :=
  (evalQsaDense? qsaRefToks qsaRefToks qsaRefToks qsaRefCos qsaRefSin qsaRefBlocks qsaRefFutureMask 4 2).isNone &&
    (evalQsaOnlineFlash? qsaRefToks qsaRefToks qsaRefToks qsaRefCos qsaRefSin qsaRefBlocks qsaRefFutureMask 4 2).isNone

/-- `kvSeqLen = 4`, `batchTokens = 4`, 8 keys. Block 0 is cached history. Block 1 is the new
    MTP tile and is gated by `qsaRefMtpMask`. -/
def qsaHistoryAgrees : Bool :=
  let hist := qsaRefToks.map fun t => { t with v := t.v.map (· + 0.25) }
  let keys := hist ++ qsaRefToks
  match evalQsaDense? qsaRefToks keys keys qsaRefCos qsaRefSin [0, 1] qsaRefMtpMask 4 2,
      evalQsaOnlineFlash? qsaRefToks keys keys qsaRefCos qsaRefSin [0, 1] qsaRefMtpMask 4 2 with
  | some dense, some flash =>
    qsaMaxAbsDiffRows dense flash < 1e-5 && qsaRowsFinite dense && qsaRowsFinite flash &&
      dense.size == 4
  | _, _ => false

end LeanInfer.Cpu
