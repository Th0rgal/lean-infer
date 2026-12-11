/-!
# In-CDSP `blk.40` MTP speculative tree decode

One doorbell step verifies a draft tree of `M = 1..8` nodes, the same cap as
`doorbellMaxBatchCap`. Node `0` is the committed root. Node `i > 0` is a speculative
child of `parentIdx[i]`, and that parent is a strictly earlier node (`parentIdx[i] < i`),
so the tree is rooted and has no cycle. The ancestor mask of that tree is a causal
`nodes × nodes` matrix in the sense of `qsaMaskCausal`, and the parent list is causal in
the sense of `MtpTreeParents.causal` (`treeParentIdx[i] ≤ i`).

Verification walks one root-to-leaf path. A child `c` of the current node is accepted
only when `draftTokens[c]` equals the target model's greedy prediction at the current
node. The committed DeltaNet state and QSA KV slot is the last accepted node, and the
bonus token is the target prediction there.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- Largest MTP tree one doorbell step may verify. Matches `doorbellMaxBatchCap`. -/
def mtpMaxTreeNodes : Nat := 8

/-- A rooted speculative tree on `0..nodes-1`. -/
structure MtpTreeSpec where
  nodes : Nat
  parentIdx : List Nat
  deriving Repr, DecidableEq, Inhabited

/-- `true` iff the tree has `1..8` nodes, `parentIdx[0] = 0`, and every later node points
    at a strictly earlier node. That bound is what makes `ancestors` terminate. -/
def MtpTreeSpec.valid (t : MtpTreeSpec) : Prop :=
  1 ≤ t.nodes ∧ t.nodes ≤ mtpMaxTreeNodes ∧
  t.parentIdx.length = t.nodes ∧
  t.parentIdx[0]! = 0 ∧
  ∀ i, 0 < i → i < t.nodes → t.parentIdx[i]! < i

def MtpTreeSpec.validBool (t : MtpTreeSpec) : Bool :=
  decide (1 ≤ t.nodes) && decide (t.nodes ≤ mtpMaxTreeNodes) &&
    decide (t.parentIdx.length = t.nodes) &&
    decide (t.parentIdx[0]! = 0) &&
    (List.range t.nodes).all fun i => decide (i = 0) || decide (t.parentIdx[i]! < i)

theorem MtpTreeSpec.valid_iff_validBool (t : MtpTreeSpec) :
    t.valid ↔ t.validBool = true := by
  unfold MtpTreeSpec.valid MtpTreeSpec.validBool
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range]
  constructor
  · intro h
    refine ⟨⟨⟨⟨h.1, h.2.1⟩, h.2.2.1⟩, h.2.2.2.1⟩, ?_⟩
    intro i hi
    by_cases h0 : i = 0
    · exact Or.inl h0
    · exact Or.inr (h.2.2.2.2 i (Nat.pos_of_ne_zero h0) hi)
  · intro h
    refine ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, ?_⟩
    intro i hi0 hi
    rcases h.2 i hi with h0 | hlt
    · exact absurd h0 (Nat.ne_of_gt hi0)
    · exact hlt

instance instDecidableMtpTreeValid : DecidablePred MtpTreeSpec.valid := fun t =>
  decidable_of_iff (t.validBool = true) (MtpTreeSpec.valid_iff_validBool t).symm

/-- One step toward the root. Stays put at `0`. -/
def mtpParentStep (t : MtpTreeSpec) (node : Nat) : Nat :=
  if node = 0 then 0 else t.parentIdx[node]!

/-- `node`, then its parent, and so on. Stops at the root instead of repeating it. -/
def ancestorChain (t : MtpTreeSpec) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, node =>
    if node = 0 then [0] else node :: ancestorChain t fuel (mtpParentStep t node)

/-- Ancestors of `node`, root first, including `node`. -/
def ancestors (t : MtpTreeSpec) (node : Nat) : List Nat :=
  (ancestorChain t (t.nodes + 1) node).reverse

/-- `mask[i][j] = true` iff `j` is `i` or an ancestor of `i`. Shape `nodes × nodes`. -/
def buildCausalTreeMask (t : MtpTreeSpec) : List (List Bool) :=
  List.range t.nodes |>.map fun i =>
    let seen := ancestors t i
    List.range t.nodes |>.map fun j => seen.contains j

/-- One accepted `blk.40` verification. -/
structure MtpVerifyResult where
  /-- Root-to-`lastAccepted` path, including the root. -/
  acceptedNodes : List Nat
  /-- Accepted draft tokens, plus the bonus token predicted at `lastAccepted`. -/
  emittedTokens : List Nat
  /-- DeltaNet state and QSA KV slot to commit. -/
  rollbackNode : Nat
  deriving Repr, DecidableEq, Inhabited

/-- First child of `cur` whose draft token matches the target prediction at `cur`. -/
def mtpAcceptChild (t : MtpTreeSpec) (draftTokens targetArgmax : List Nat) (cur : Nat) : Option Nat :=
  (List.range t.nodes).find? fun c =>
    decide (cur < c) && t.parentIdx[c]! == cur && draftTokens[c]! == targetArgmax[cur]!

/-- Commit `cur`. `acc` is the accepted path before `cur`, root first.
    Emitted tokens are the drafts of the accepted nodes after the committed root, plus the
    bonus prediction at `cur`. The root draft was already committed, so it is not emitted again. -/
def mtpFinish (draftTokens targetArgmax : List Nat) (cur : Nat) (acc : List Nat) : MtpVerifyResult :=
  let path := acc ++ [cur]
  { acceptedNodes := path
    emittedTokens := path.tail.map (fun i => draftTokens[i]!) ++ [targetArgmax[cur]!]
    rollbackNode := cur }

/-- Walk from `cur`. `fuel` is the remaining nodes; `acc` is the accepted path before `cur`. -/
def verifyMtpWalk (t : MtpTreeSpec) (draftTokens targetArgmax : List Nat) :
    Nat → Nat → List Nat → MtpVerifyResult
  | 0, cur, acc => mtpFinish draftTokens targetArgmax cur acc
  | fuel + 1, cur, acc =>
    match mtpAcceptChild t draftTokens targetArgmax cur with
    | none => mtpFinish draftTokens targetArgmax cur acc
    | some c => verifyMtpWalk t draftTokens targetArgmax fuel c (acc ++ [cur])

/-- Verify a draft tree against the target model's greedy next-token at each node.
    Returns `none` unless the tree is valid and both token lists have length `nodes`. -/
def verifyMtpDraft (t : MtpTreeSpec) (draftTokens targetArgmax : List Nat) : Option MtpVerifyResult :=
  if decide t.valid && draftTokens.length == t.nodes && targetArgmax.length == t.nodes then
    some (verifyMtpWalk t draftTokens targetArgmax t.nodes 0 [])
  else
    none

end LeanInfer.Contracts
