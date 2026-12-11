import LeanInfer.Contracts.MtpTree
import LeanInfer.Contracts.QsaFlash
import LeanInfer.Contracts.DeltaNet

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# `blk.40` MTP tree verification

A valid tree builds a causal `nodes × nodes` mask (`qsaMaskCausal`) and a causal parent list
(`MtpTreeParents.causal`). A successful `verifyMtpDraft` returns a non-empty accept path whose
emitted tokens stay inside `1..nodes` and whose rollback node is inside the tree.
-/

private theorem chain_le (t : MtpTreeSpec) (hv : t.valid) :
    ∀ fuel node, node < t.nodes → ∀ a, a ∈ ancestorChain t fuel node → a ≤ node := by
  intro fuel
  induction fuel with
  | zero =>
    intro node _ a ha
    simp [ancestorChain] at ha
  | succ fuel ih =>
    intro node hnode a ha
    simp only [ancestorChain] at ha
    by_cases h0 : node = 0
    · simp [h0] at ha
      omega
    · simp [h0, List.mem_cons] at ha
      rcases ha with rfl | ha
      · omega
      · have hlt : t.parentIdx[node]! < node :=
          hv.2.2.2.2 node (Nat.pos_of_ne_zero h0) hnode
        have hstep : mtpParentStep t node = t.parentIdx[node]! := by
          unfold mtpParentStep
          simp [h0]
        have hpnode : mtpParentStep t node < t.nodes := by
          rw [hstep]
          exact Nat.lt_trans hlt hnode
        have := ih (mtpParentStep t node) hpnode a ha
        omega

private theorem chain_self (t : MtpTreeSpec) (fuel node : Nat) :
    node ∈ ancestorChain t (fuel + 1) node := by
  simp only [ancestorChain]
  by_cases h0 : node = 0
  · simp [h0]
  · simp [h0]

private theorem contains_get (seen : List Nat) (cols j : Nat) (hj : j < cols) :
    (List.range cols |>.map fun k => seen.contains k)[j]'(by
      simp [List.length_map, List.length_range]; omega) = decide (j ∈ seen) := by
  simp [List.getElem_map, List.getElem_range]

theorem mtp_tree_mask_shape_and_causal (t : MtpTreeSpec) (hv : t.valid) :
    qsaMaskShape (buildCausalTreeMask t) t.nodes t.nodes = true ∧
    qsaMaskCausal (buildCausalTreeMask t) = true := by
  constructor
  · rw [qsaMaskShape, Bool.and_eq_true]
    constructor
    · simp [buildCausalTreeMask, List.length_map, List.length_range]
    · rw [List.all_eq_true]
      intro row hrow
      simp only [buildCausalTreeMask, List.mem_map, List.mem_range] at hrow
      rcases hrow with ⟨_, _, rfl⟩
      simp [List.length_map, List.length_range]
  · unfold qsaMaskCausal
    rw [List.all_eq_true]
    intro i hi
    have hiNode : i < t.nodes := by
      have hlen : (buildCausalTreeMask t).length = t.nodes := by
        simp [buildCausalTreeMask, List.length_map, List.length_range]
      exact hlen ▸ List.mem_range.mp hi
    have hrow : (buildCausalTreeMask t)[i]? =
        some (List.range t.nodes |>.map fun k => decide (k ∈ ancestors t i)) := by
      simp [buildCausalTreeMask, hiNode, List.getElem_range]
    rw [hrow]
    unfold qsaRowCausal
    rw [List.all_eq_true]
    intro j hj
    have hjNode : j < t.nodes := by
      rw [List.mem_range, List.length_map, List.length_range] at hj
      exact hj
    rw [qsaCellCausal]
    have hget : (List.range t.nodes |>.map fun k => decide (k ∈ ancestors t i))[j]? =
        some (decide (j ∈ ancestors t i)) := by
      simp [hjNode]
    rw [hget]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨?_, ?_⟩
    · intro hgt
      have hne : j ∉ ancestors t i := by
        intro hmem
        have hle : j ≤ i := chain_le t hv (t.nodes + 1) i hiNode j (List.mem_reverse.mp hmem)
        exact Nat.not_lt.mpr hle hgt
      rw [decide_eq_false hne]
      rfl
    · intro heq
      subst heq
      exact List.mem_reverse.mpr (chain_self t t.nodes i)

theorem mtp_parents_deltaNet_causal (t : MtpTreeSpec) (hv : t.valid) :
    (mtpTreeOf t.parentIdx).causal := by
  refine ⟨by simp [mtpTreeOf, hv.2.2.1], ?_⟩
  intro i hi
  simp only [mtpTreeOf] at hi ⊢
  have hlen : t.parentIdx.length = t.nodes := hv.2.2.1
  have hi' : i < t.nodes := by omega
  cases i with
  | zero =>
    simp [hv.2.2.2.1]
  | succ i =>
    have hlt : t.parentIdx[i + 1]! < i + 1 := hv.2.2.2.2 (i + 1) (by omega) (by omega)
    omega

private theorem mtpAcceptChild_spec (t : MtpTreeSpec) (draft target : List Nat) (cur c : Nat)
    (h : mtpAcceptChild t draft target cur = some c) :
    cur < c ∧ c < t.nodes := by
  have hmem : c ∈ List.range t.nodes := by
    have hpred : (decide (cur < c) && t.parentIdx[c]! == cur && draft[c]! == target[cur]!) = true := by
      simpa [mtpAcceptChild] using List.find?_some h
    exact List.mem_of_find?_eq_some h
  have hc' : c < t.nodes := List.mem_range.mp hmem
  have hlt : cur < c := by
    have hpred : (decide (cur < c) && t.parentIdx[c]! == cur && draft[c]! == target[cur]!) = true := by
      simpa [mtpAcceptChild] using List.find?_some h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hpred
    exact hpred.1.1
  exact ⟨hlt, hc'⟩

private theorem verifyWalk_rollback (t : MtpTreeSpec) (draft target : List Nat)
    (fuel cur : Nat) (acc : List Nat) (hcur : cur < t.nodes) :
    (verifyMtpWalk t draft target fuel cur acc).rollbackNode < t.nodes := by
  induction fuel generalizing cur acc with
  | zero =>
    simp [verifyMtpWalk, mtpFinish, hcur]
  | succ fuel ih =>
    cases hchild : mtpAcceptChild t draft target cur with
    | none =>
      simp [verifyMtpWalk, hchild, mtpFinish, hcur]
    | some c =>
      obtain ⟨_, hcn⟩ := mtpAcceptChild_spec t draft target cur c hchild
      simpa [verifyMtpWalk, hchild] using ih c (acc ++ [cur]) hcn

private theorem finish_emit_length (draft target : List Nat) (cur : Nat) (acc : List Nat) :
    (mtpFinish draft target cur acc).emittedTokens.length =
      (mtpFinish draft target cur acc).acceptedNodes.length := by
  unfold mtpFinish
  rw [List.length_append, List.length_map, List.length_singleton, List.length_tail,
    List.length_append, List.length_singleton, Nat.add_sub_cancel]

private theorem verifyWalk_emit_length (t : MtpTreeSpec) (draft target : List Nat)
    (fuel cur : Nat) (acc : List Nat) :
    (verifyMtpWalk t draft target fuel cur acc).emittedTokens.length =
      (verifyMtpWalk t draft target fuel cur acc).acceptedNodes.length := by
  induction fuel generalizing cur acc with
  | zero =>
    simpa [verifyMtpWalk] using finish_emit_length draft target cur acc
  | succ fuel ih =>
    cases hchild : mtpAcceptChild t draft target cur with
    | none =>
      simpa [verifyMtpWalk, hchild] using finish_emit_length draft target cur acc
    | some c =>
      simpa [verifyMtpWalk, hchild] using ih c (acc ++ [cur])

private theorem verifyWalk_nonempty (t : MtpTreeSpec) (draft target : List Nat)
    (fuel cur : Nat) (acc : List Nat) :
    1 ≤ (verifyMtpWalk t draft target fuel cur acc).acceptedNodes.length := by
  induction fuel generalizing cur acc with
  | zero =>
    simp only [verifyMtpWalk, mtpFinish, List.length_append, List.length_singleton]
    omega
  | succ fuel ih =>
    cases hchild : mtpAcceptChild t draft target cur with
    | none =>
      simp only [verifyMtpWalk, hchild, mtpFinish, List.length_append, List.length_singleton]
      omega
    | some c =>
      simpa [verifyMtpWalk, hchild] using ih c (acc ++ [cur])

private theorem verifyWalk_path_le (t : MtpTreeSpec) (draft target : List Nat) :
    ∀ fuel cur acc, cur < t.nodes → acc.length ≤ cur →
      (verifyMtpWalk t draft target fuel cur acc).acceptedNodes.length ≤ t.nodes
  | 0, cur, acc, hcur, hacc => by
      simp only [verifyMtpWalk, mtpFinish]
      rw [List.length_append, List.length_singleton]
      exact (Nat.add_one_le_iff).mpr (Nat.lt_of_le_of_lt hacc hcur)
  | fuel + 1, cur, acc, hcur, hacc => by
      cases hchild : mtpAcceptChild t draft target cur with
      | none =>
        simp only [verifyMtpWalk, hchild, mtpFinish]
        rw [List.length_append, List.length_singleton]
        exact (Nat.add_one_le_iff).mpr (Nat.lt_of_le_of_lt hacc hcur)
      | some c =>
        obtain ⟨hlt, hcn⟩ := mtpAcceptChild_spec t draft target cur c hchild
        have hacc' : (acc ++ [cur]).length ≤ c := by
          rw [List.length_append, List.length_singleton]
          exact (Nat.add_one_le_iff).mpr (Nat.lt_of_le_of_lt hacc hlt)
        simpa [verifyMtpWalk, hchild] using
          verifyWalk_path_le t draft target fuel c (acc ++ [cur]) hcn hacc'

theorem verifyMtpDraft_bounds (t : MtpTreeSpec) (draft target : List Nat) (res : MtpVerifyResult)
    (h : verifyMtpDraft t draft target = some res) :
    1 ≤ res.emittedTokens.length ∧ res.emittedTokens.length ≤ t.nodes ∧
      res.rollbackNode < t.nodes := by
  unfold verifyMtpDraft at h
  by_cases hok : (decide t.valid && draft.length == t.nodes && target.length == t.nodes) = true
  · simp only [hok] at h
    have hwalk : verifyMtpWalk t draft target t.nodes 0 [] = res := by
      simpa using h
    subst hwalk
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    have hnode : (0 : Nat) < t.nodes := by
      have hv := hok.1
      unfold MtpTreeSpec.valid at hv
      omega
    have hrb := verifyWalk_rollback t draft target t.nodes 0 [] hnode
    have hpath := verifyWalk_path_le t draft target t.nodes 0 [] hnode (by
      rw [List.length_nil]; exact Nat.zero_le _)
    have hlen := verifyWalk_emit_length t draft target t.nodes 0 []
    have hne := verifyWalk_nonempty t draft target t.nodes 0 []
    have hpos : 1 ≤ (verifyMtpWalk t draft target t.nodes 0 []).emittedTokens.length := by
      rw [hlen]
      exact hne
    have hle : (verifyMtpWalk t draft target t.nodes 0 []).emittedTokens.length ≤ t.nodes := by
      rw [hlen]
      exact hpath
    exact ⟨hpos, hle, hrb⟩
  · simp only [hok] at h
    cases h

/-! ## Concrete traces -/

def mtpTree1 : MtpTreeSpec := { nodes := 1, parentIdx := [0] }

theorem mtp_trace_m1 :
    verifyMtpDraft mtpTree1 [7] [9] =
      some { acceptedNodes := [0], emittedTokens := [9], rollbackNode := 0 } := by
  decide

def mtpTree4 : MtpTreeSpec := { nodes := 4, parentIdx := [0, 0, 0, 2] }

/-- Partial accept: the first child of the root matches, the next does not. -/
theorem mtp_trace_m4_partial :
    verifyMtpDraft mtpTree4 [1, 4, 5, 6] [4, 8, 5, 6] =
      some { acceptedNodes := [0, 1], emittedTokens := [4, 8], rollbackNode := 1 } := by
  decide

/-- Full accept along `0 → 2 → 3`. Node 1 is the rejected sibling of 2. -/
theorem mtp_trace_m4_full :
    verifyMtpDraft mtpTree4 [1, 9, 4, 5] [4, 0, 5, 7] =
      some { acceptedNodes := [0, 2, 3], emittedTokens := [4, 5, 7], rollbackNode := 3 } := by
  decide

def mtpTree8 : MtpTreeSpec :=
  { nodes := 8, parentIdx := [0, 0, 1, 2, 3, 4, 5, 6] }

/-- `M = 8` chain. Every draft matches, so the walk reaches the leaf. -/
theorem mtp_trace_m8 :
    verifyMtpDraft mtpTree8 [0, 1, 2, 3, 4, 5, 6, 7] [1, 2, 3, 4, 5, 6, 7, 9] =
      some {
        acceptedNodes := [0, 1, 2, 3, 4, 5, 6, 7]
        emittedTokens := [1, 2, 3, 4, 5, 6, 7, 9]
        rollbackNode := 7 } := by
  decide

/-! ## Mutant refutations -/

theorem mtp_mutant_nodes0 :
    ¬({ nodes := 0, parentIdx := [] } : MtpTreeSpec).valid := by
  decide

theorem mtp_mutant_nodes9 :
    ¬({ nodes := 9, parentIdx := List.range 9 } : MtpTreeSpec).valid := by
  decide

theorem mtp_mutant_nonroot :
    ¬({ nodes := 2, parentIdx := [1, 0] } : MtpTreeSpec).valid := by
  decide

theorem mtp_mutant_self_parent :
    ¬({ nodes := 2, parentIdx := [0, 1] } : MtpTreeSpec).valid := by
  decide

theorem mtp_mutant_future_parent :
    ¬({ nodes := 3, parentIdx := [0, 2, 0] } : MtpTreeSpec).valid := by
  decide

theorem mtp_mutant_draft_length :
    verifyMtpDraft mtpTree4 [1, 4, 5] [4, 8, 5, 6] = none := by
  decide

end LeanInfer.Proofs
