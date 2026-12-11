# Spec Card — Wave 5 (part 1): in-CDSP `blk.40` MTP speculative tree

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w5-mtp-tree` off `origin/main` at `3097905`.
- **Files**
  - `LeanInfer/Contracts/MtpTree.lean` (tree spec, ancestor mask, verify walk; `0 import Lean`)
  - `LeanInfer/Proofs/MtpTreeProofs.lean` (kernel proofs, `M = 1/4/8` traces, mutant refutations)
  - `LeanInfer/Cpu/MtpTreeRef.lean` (deterministic next-token oracle, speculative vs greedy)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferCpu.lean`, `LeanInfer/Cpu/CpuTestCli.lean`

### Spec Card: `LeanInfer.Contracts.MtpTree` (`feat/w5-mtp-tree`, `LeanInfer/Contracts/MtpTree.lean`, `LeanInfer/Proofs/MtpTreeProofs.lean`)

- **Intent & violation harm:** One doorbell step verifies a draft tree of `M = 1..8` nodes, the same cap as `doorbellMaxBatchCap`. A parent that is not strictly earlier lets the walk cycle. A mask that marks a non-ancestor, or a cell above the diagonal, lets a query attend to a token that has not been committed. Accepting a mismatched draft, or emitting the already-committed root again, desynchronizes the committed DeltaNet state and QSA KV slot from the greedy continuation.

- **Requirement mapping:**
  - `R1` (`1 ≤ nodes ≤ 8`, `parentIdx.length = nodes`, `parentIdx[0] = 0`, and `parentIdx[i] < i` for every later node) → `MtpTreeSpec.valid`, `MtpTreeSpec.validBool`, `MtpTreeSpec.valid_iff_validBool`
  - `R2` (the ancestor mask is `nodes × nodes`, the diagonal is set, and every cell with `j > i` is clear) → `buildCausalTreeMask`, `mtp_tree_mask_shape_and_causal`
  - `R3` (the parent list is causal for `MtpTreeParents.causal`, which only requires `treeParentIdx[i] ≤ i`) → `mtp_parents_deltaNet_causal`
  - `R4` (a child `c` of `cur` is accepted only when `cur < c`, `parentIdx[c] = cur`, and `draft[c] = target[cur]`; `List.find?` keeps the lowest index when two siblings share that draft token; the walk stops at that child or at the leaf) → `mtpAcceptChild`, `verifyMtpWalk`
  - `R5` (emitted tokens are the drafts on `path.tail` plus the bonus `target[cur]`; the committed root draft is not emitted again; `1 ≤ emittedTokens.length ≤ nodes` and `rollbackNode < nodes`) → `mtpFinish`, `verifyMtpDraft_bounds`
  - `R6` (`verifyMtpDraft` returns `none` unless the tree is valid and both token lists have length `nodes`) → `verifyMtpDraft`
  - `R7` (on a successful verification, `emittedTokens` is exactly `acceptedNodes.map (target[·]!)`) → `verifyMtpDraft_greedy_equiv`

- **Verification / runtime boundary:** `verifyMtpDraft` sees only the tree, the draft tokens, and the target argmax at each node. It does not see the model weights or the KV cache. The host MUST commit `rollbackNode` and append only `emittedTokens` (`1..M` new tokens) before the next doorbell step. The ancestor chain stops at the root, so `ancestors t i` is the root-to-`i` path and not a list padded with extra zeros.
- **DeltaNet state slots:** `DeltaNetRef.evalDeltaNetTree?` stores one post-node state per token, 0-indexed. At `i = 0`, `p = 0` reads `S_init` (the zero state carried into the tree) and writes `states[0]`. At `i > 0`, `p < i` reads `states[p]`, the state written after node `p`; `p = i` is the sequential carry, not an MTP parent. `MtpTreeSpec.parentIdx` is that same index: `parentIdx[0] = 0` and `parentIdx[i] < i`, with no `+1` shift onto `treeParentIdx`. `rollbackNode` is the last accepted node, so the state to commit is exactly `states[rollbackNode]`.
- **Tie-break:** `mtpAcceptChild` is `List.find?` over `0 ..< nodes`. When two children of `cur` draft the same token, the lowest index is accepted and the later sibling is skipped.

- **Reachable positive trace:** `verifyMtpDraft mtpTree1 [7] [9]` returns accepted `[0]`, emitted `[9]`, rollback `0` (`mtp_trace_m1`). `verifyMtpDraft mtpTree4 [1, 4, 5, 6] [4, 8, 5, 6]` returns `[0, 1]`, `[4, 8]`, rollback `1` (`mtp_trace_m4_partial`). `verifyMtpDraft mtpTree4 [1, 9, 4, 5] [4, 0, 5, 7]` returns `[0, 2, 3]`, `[4, 5, 7]`, rollback `3` (`mtp_trace_m4_full`). `verifyMtpDraft mtpTree8 [0, 1, 2, 3, 4, 5, 6, 7] [1, 2, 3, 4, 5, 6, 7, 9]` returns the full chain and `[1, 2, 3, 4, 5, 6, 7, 9]`, rollback `7` (`mtp_trace_m8`).

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `MtpTreeSpec.valid_iff_validBool`, `mtp_tree_mask_shape_and_causal`, `mtp_parents_deltaNet_causal`, `verifyMtpDraft_bounds`, `verifyMtpDraft_greedy_equiv`, the four traces. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** `nodes = 0`, `nodes = 9`, `parentIdx = [1, 0]`, `[0, 1]`, `[0, 2, 0]`, and a draft shorter than `nodes`. Each is `¬ valid` or `verifyMtpDraft = none`.
  - **Unchecked (TCB):** the CDSP leaf that writes `targetArgmax`, the host's duty to commit `rollbackNode`, and the model that produced the draft. The CPU reference checks a deterministic `oracleNext` against greedy decode, not the quantized HVX tile format.
  - **Outside scope:** `linfer serve`, the UFS prefix cache, `receipts.json` auto-tuning, and any new C. `c/` and `TRUSTED.md` are not modified.

- **Host enforcement:** `linfer-cpu-test` fails unless speculative decode emits only `res.emittedTokens` (`1..M` new tokens per round) and matches `greedyDecode` bit for bit. On the chain `parentIdx = [0, 0, 1, 2]`: six full-accept rounds emit `4` new tokens each (`1 + 6 * 4 = 25`), eight rounds with `accept = 2` emit `2` (`1 + 8 * 2 = 17`), and eight rounds of a garbage drafter (`draft[i] = 999` for `i > 0`) emit the bonus token only (`1 + 8 * 1 = 9`). On the branch `mtpTreeBranch4` (`parentIdx = [0, 0, 0, 2]`): `mask[2][1] = false`, `mask[3][1] = false`, `mask[3][2] = true`, and six rounds that mismatch node `1` but match `0 → 2 → 3` emit `3` new tokens each (`1 + 6 * 3 = 19`). A three-token draft on a four-node tree is refused.
