import LeanInfer.Contracts.MtpTree

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for `blk.40` speculative tree verification

`oracleNext` is a deterministic next-token function of the committed history. Greedy decode
asks it once per emitted token. Speculative decode starts from the already-committed anchor
token, proposes an `M = 4` tree whose `draft[0]` is that anchor, and appends only
`res.emittedTokens` (`1..M` new tokens). Matching drafts, a rejected branch, a garbage
drafter, and a branching tree must all reproduce the greedy sequence bit for bit.
-/

def oracleNext (history : List Nat) : Nat :=
  match history.reverse.head? with
  | none => 1
  | some last => (last * 3 + history.length) % 17 + 1

def greedyDecode (steps : Nat) : List Nat :=
  let rec go (fuel : Nat) (history emitted : List Nat) : List Nat :=
    match fuel with
    | 0 => emitted.reverse
    | fuel + 1 =>
      let tok := oracleNext history
      go fuel (history ++ [tok]) (tok :: emitted)
  go steps [] []

/-- One speculative step. `history` is the committed tokens before the anchor, and
    `draftTokens[0]` is that already-committed anchor. `targetArgmax[i]` is `oracleNext` of
    `committed ++` the root-to-`i` drafts, so at the root `committed ++ [anchor] = history ++ [anchor]`. -/
def targetAt (t : MtpTreeSpec) (committed draftTokens : List Nat) : List Nat :=
  List.range t.nodes |>.map fun i =>
    let seen := (ancestors t i).map fun j => draftTokens[j]!
    oracleNext (committed ++ seen)

/-- Greedy continuation of `history` for `steps` tokens. -/
def greedyFrom (history : List Nat) (steps : Nat) : List Nat :=
  let rec go (fuel : Nat) (hist acc : List Nat) : List Nat :=
    match fuel with
    | 0 => acc.reverse
    | fuel + 1 =>
      let tok := oracleNext hist
      go fuel (hist ++ [tok]) (tok :: acc)
  go steps history []

/-- `draft[0]` is the already-committed anchor. Later drafts are `oracleNext` of the tokens
    plus the drafts of that node's proper ancestors when the depth is below `accept`, and one
    past it otherwise. -/
def guidedDraft (t : MtpTreeSpec) (committed : List Nat) (anchor accept : Nat) : List Nat :=
  let rec go (fuel i : Nat) (draft : List Nat) : List Nat :=
    match fuel with
    | 0 => draft
    | fuel + 1 =>
      if i ≥ t.nodes then
        draft
      else
        let seen := ((ancestors t i).filter (· != i)).map fun j => draft[j]!
        let pred := oracleNext (committed ++ seen)
        let depth := (ancestors t i).length - 1
        let tok := if i = 0 then anchor else if depth < accept then pred else pred + 1
        go fuel (i + 1) (draft ++ [tok])
  go t.nodes 0 []

/-- Same as `guidedDraft`, except node `1` (first child of the root) always mismatches. -/
def branchingDraft (t : MtpTreeSpec) (committed : List Nat) (anchor : Nat) : List Nat :=
  let rec go (fuel i : Nat) (draft : List Nat) : List Nat :=
    match fuel with
    | 0 => draft
    | fuel + 1 =>
      if i ≥ t.nodes then
        draft
      else
        let seen := ((ancestors t i).filter (· != i)).map fun j => draft[j]!
        let pred := oracleNext (committed ++ seen)
        let tok := if i = 0 then anchor else if i = 1 then pred + 1 else pred
        go fuel (i + 1) (draft ++ [tok])
  go t.nodes 0 []

/-- `draft[0]` is the anchor; every later draft is garbage (`999`). -/
def garbageDraft (t : MtpTreeSpec) (anchor : Nat) : List Nat :=
  List.range t.nodes |>.map fun i => if i = 0 then anchor else 999

/-- Parent-before-child order, so `draft[0..i)` already holds the ancestors of `i`. -/
def parentBeforeChild (t : MtpTreeSpec) : Bool :=
  (List.range t.nodes).all fun i =>
    (ancestors t i).all fun j => decide (j ≤ i)

/-- `history = committed ++ [anchor]`. Emit only `res.emittedTokens` (`1..nodes` new tokens). -/
def specStep (t : MtpTreeSpec) (history : List Nat) (draft : List Nat) : Option (List Nat × List Nat) :=
  match history.getLast? with
  | none => none
  | some anchor =>
    let committed := history.dropLast
    if draft[0]! != anchor then
      none
    else
      let target := targetAt t committed draft
      match verifyMtpDraft t draft target with
      | none => none
      | some res => some (history ++ res.emittedTokens, res.emittedTokens)

def specDecodeWith (rounds : Nat) (t : MtpTreeSpec)
    (propose : List Nat → Nat → List Nat) : Option (List Nat) :=
  let tok0 := oracleNext []
  let rec go (fuel : Nat) (history emitted : List Nat) : Option (List Nat) :=
    match fuel with
    | 0 => some emitted
    | fuel + 1 =>
      match history.getLast? with
      | none => none
      | some anchor =>
        let committed := history.dropLast
        let draft := propose committed anchor
        match specStep t history draft with
        | none => none
        | some (history', fresh) => go fuel history' (emitted ++ fresh)
  go rounds [tok0] [tok0]

def specDecode (rounds : Nat) (t : MtpTreeSpec) (accept : Nat) : Option (List Nat) :=
  specDecodeWith rounds t fun committed anchor => guidedDraft t committed anchor accept

/-- Chain tree. Depth of node `i` is `i`, so `accept = 4` matches every child. -/
def mtpTree4 : MtpTreeSpec := { nodes := 4, parentIdx := [0, 0, 1, 2] }

/-- Branching tree: nodes `1` and `2` are children of the root, node `3` is a child of `2`. -/
def mtpTreeBranch4 : MtpTreeSpec := { nodes := 4, parentIdx := [0, 0, 0, 2] }

/-- `M = 4` chain, every proposed branch matches. Full accept emits `4` new tokens per round:
    the committed anchor plus `6 * 4 = 25`. -/
def mtpMatchAgrees : Bool :=
  specDecode 6 mtpTree4 4 == some (greedyDecode 25)

/-- `M = 4` chain, only the first speculative child matches (`accept = 2`). Each round emits
    `2` new tokens: the committed anchor plus `8 * 2 = 17`. -/
def mtpRollbackAgrees : Bool :=
  specDecode 8 mtpTree4 2 == some (greedyDecode 17)

/-- Every speculative draft is `999`. Each round emits only the bonus token:
    the committed anchor plus `8 * 1 = 9`. -/
def mtpGarbageDrafterAgrees : Bool :=
  specDecodeWith 8 mtpTree4 (fun _ anchor => garbageDraft mtpTree4 anchor) == some (greedyDecode 9)

/-- Sibling isolation: node `2` does not attend to node `1`, and node `3` attends to `2` but not `1`. -/
def mtpBranchMask : Bool :=
  let mask := buildCausalTreeMask mtpTreeBranch4
  mask.length == 4 &&
    mask[2]!.length == 4 && !mask[2]![1]! &&
    mask[3]!.length == 4 && !mask[3]![1]! && mask[3]![2]!

/-- Node `1` mismatches, so the walk skips it and accepts `0 → 2 → 3` (`3` new tokens per round). -/
def mtpBranchAgrees : Bool :=
  mtpBranchMask &&
    specDecodeWith 6 mtpTreeBranch4 (fun committed anchor => branchingDraft mtpTreeBranch4 committed anchor) ==
      some (greedyDecode 19)

/-- A draft whose length is not the tree width is refused. -/
def mtpShortDraftRefused : Bool :=
  (verifyMtpDraft mtpTree4 [1, 2, 3] [1, 2, 3, 4]).isNone &&
    parentBeforeChild mtpTree4 && parentBeforeChild mtpTreeBranch4

end LeanInfer.Cpu
