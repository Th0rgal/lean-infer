import LeanInfer.Contracts.MtpTree

namespace LeanInfer.Cpu

open LeanInfer.Contracts

/-!
# CPU reference for `blk.40` speculative tree verification

`oracleNext` is a deterministic next-token function of the committed history. Greedy decode
asks it once per emitted token. Speculative decode proposes an `M = 4` tree, verifies it with
`verifyMtpDraft`, commits `rollbackNode`, and appends the emitted tokens. Matching drafts and
a rejected branch must both reproduce the greedy sequence bit for bit.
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

/-- One speculative step. `draftTokens[0]` is the committed root token. `targetArgmax[i]` is
    `oracleNext` of the history extended by the root-to-`i` drafts. -/
def targetAt (t : MtpTreeSpec) (history draftTokens : List Nat) : List Nat :=
  List.range t.nodes |>.map fun i =>
    let seen := (ancestors t i).map fun j => draftTokens[j]!
    oracleNext (history ++ seen)

/-- Greedy continuation of `history` for `steps` tokens. -/
def greedyFrom (history : List Nat) (steps : Nat) : List Nat :=
  let rec go (fuel : Nat) (hist acc : List Nat) : List Nat :=
    match fuel with
    | 0 => acc.reverse
    | fuel + 1 =>
      let tok := oracleNext hist
      go fuel (hist ++ [tok]) (tok :: acc)
  go steps history []

/-- Draft `i` is `oracleNext` of the history plus the drafts of `i`'s proper ancestors,
    when that depth is below `accept`, and one past it otherwise. -/
def guidedDraft (t : MtpTreeSpec) (history : List Nat) (accept : Nat) : List Nat :=
  let rec go (fuel i : Nat) (draft : List Nat) : List Nat :=
    match fuel with
    | 0 => draft
    | fuel + 1 =>
      if i ≥ t.nodes then
        draft
      else
        let seen := ((ancestors t i).filter (· != i)).map fun j => draft[j]!
        let pred := oracleNext (history ++ seen)
        let depth := (ancestors t i).length - 1
        let tok := if i = 0 ∨ depth < accept then pred else pred + 1
        go fuel (i + 1) (draft ++ [tok])
  go t.nodes 0 []

/-- Parent-before-child order, so `draft[0..i)` already holds the ancestors of `i`. -/
def parentBeforeChild (t : MtpTreeSpec) : Bool :=
  (List.range t.nodes).all fun i =>
    (ancestors t i).all fun j => decide (j ≤ i)

def specStep (t : MtpTreeSpec) (history : List Nat) (draft : List Nat) : Option (List Nat × List Nat) :=
  let target := targetAt t history draft
  match verifyMtpDraft t draft target with
  | none => none
  | some res =>
    let out := [draft[0]!] ++ res.emittedTokens
    some (history ++ out, out)

def specDecode (rounds : Nat) (t : MtpTreeSpec) (accept : Nat) : Option (List Nat) :=
  let rec go (fuel : Nat) (history emitted : List Nat) : Option (List Nat) :=
    match fuel with
    | 0 => some emitted
    | fuel + 1 =>
      let draft := guidedDraft t history accept
      match specStep t history draft with
      | none => none
      | some (history', fresh) => go fuel history' (emitted ++ fresh)
  go rounds [] []

def mtpTree4 : MtpTreeSpec := { nodes := 4, parentIdx := [0, 0, 1, 2] }

/-- `M = 4`, every proposed branch matches the oracle. -/
def mtpMatchAgrees : Bool :=
  specDecode 6 mtpTree4 4 == some (greedyDecode 30)

/-- `M = 4`, only the first speculative child matches. The rejected branch rolls back. -/
def mtpRollbackAgrees : Bool :=
  specDecode 8 mtpTree4 2 == some (greedyDecode 24)

/-- A draft whose length is not the tree width is refused. -/
def mtpShortDraftRefused : Bool :=
  (verifyMtpDraft mtpTree4 [1, 2, 3] [1, 2, 3, 4]).isNone && parentBeforeChild mtpTree4

end LeanInfer.Cpu
