import LeanInfer.Contracts.QsaFlash

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# VTCM QSA FlashAttention safety

A valid `QsaVtcmConfig` keeps Q+gate, the new K/V, the FP32 scratch, and the attention output
pairwise disjoint, 128 B aligned, and inside the 8 MB VTCM. Every step accepted by `planQsaStep`
selects at most the top-512 tokens and carries a causal MTP tree mask.
-/

theorem qsa_vtcm_regions_disjoint (cfg : QsaVtcmConfig) (h : cfg.valid) :
    QsaRegion.disjoint cfg.qAndGate cfg.kvNew ∧
    QsaRegion.disjoint cfg.qAndGate cfg.scratch ∧
    QsaRegion.disjoint cfg.qAndGate cfg.attnOut ∧
    QsaRegion.disjoint cfg.kvNew cfg.scratch ∧
    QsaRegion.disjoint cfg.kvNew cfg.attnOut ∧
    QsaRegion.disjoint cfg.scratch cfg.attnOut ∧
    QsaRegion.fits cfg.qAndGate cfg.vtcmTotalBytes ∧
    QsaRegion.fits cfg.kvNew cfg.vtcmTotalBytes ∧
    QsaRegion.fits cfg.scratch cfg.vtcmTotalBytes ∧
    QsaRegion.fits cfg.attnOut cfg.vtcmTotalBytes := by
  unfold QsaVtcmConfig.valid at h
  obtain ⟨_, hQ, hK, hS, hA, hQK, hQS, hQA, hKS, hKA, hSA, _⟩ := h
  exact ⟨hQK, hQS, hQA, hKS, hKA, hSA, hQ, hK, hS, hA⟩

theorem qsa_buffers_meet_floors (cfg : QsaVtcmConfig) (h : cfg.valid) :
    qsaQAndGateMinBytes cfg ≤ cfg.qAndGateBytes ∧
    qsaKvNewMinBytes cfg ≤ cfg.kvNewBytes ∧
    qsaScratchMinBytes cfg ≤ cfg.scratchBytes ∧
    qsaAttnOutMinBytes cfg ≤ cfg.attnOutBytes ∧
    cfg.blockSize * cfg.maxActiveBlocks ≤ 512 := by
  unfold QsaVtcmConfig.valid at h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hQ, hK, hS, hA, _, _, _, _, _, _, _, _, _, hTop, _, _⟩ := h
  exact ⟨hQ, hK, hS, hA, hTop⟩

private theorem plan_shape (cfg : QsaVtcmConfig) (layerIdx batchTokens kvSeqLen : Nat)
    (activeBlocks : List Nat) (treeMask : List (List Bool)) (plan : QsaStepPlan)
    (h : planQsaStep cfg layerIdx batchTokens kvSeqLen activeBlocks treeMask = some plan) :
    cfg.valid ∧ layerIdx < cfg.numLayers ∧ 1 ≤ batchTokens ∧ batchTokens ≤ cfg.maxBatchTokens ∧
      kvSeqLen + batchTokens ≤ cfg.maxKvSeqLen ∧
      1 ≤ activeBlocks.length ∧ activeBlocks.length ≤ cfg.maxActiveBlocks ∧
      qsaBlocksDistinct activeBlocks ∧
      qsaBlocksInRange activeBlocks cfg.blockSize kvSeqLen batchTokens ∧
      qsaMaskShape treeMask batchTokens batchTokens ∧ qsaMaskCausal treeMask ∧
      plan = {
        layerIdx := layerIdx
        batchTokens := batchTokens
        kvSeqLen := kvSeqLen
        activeBlocks := activeBlocks
        treeMask := treeMask
      } := by
  unfold planQsaStep at h
  split at h
  · rename_i hok
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
    cases h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hValid, hLayer⟩, hLo⟩, hHi⟩, hKv⟩, hNonempty⟩, hLen⟩, hDist⟩, hRange⟩, hShape⟩, hCausal⟩ := hok
    exact ⟨hValid, hLayer, hLo, hHi, hKv, hNonempty, hLen, hDist, hRange, hShape, hCausal, rfl⟩
  · cases h

theorem qsa_plan_causal_and_bounded (cfg : QsaVtcmConfig) (layerIdx batchTokens kvSeqLen : Nat)
    (activeBlocks : List Nat) (treeMask : List (List Bool)) (plan : QsaStepPlan)
    (h : planQsaStep cfg layerIdx batchTokens kvSeqLen activeBlocks treeMask = some plan) :
    plan.layerIdx < cfg.numLayers ∧
    1 ≤ plan.batchTokens ∧ plan.batchTokens ≤ cfg.maxBatchTokens ∧
    plan.kvSeqLen + plan.batchTokens ≤ cfg.maxKvSeqLen ∧
    1 ≤ plan.activeBlocks.length ∧ plan.activeBlocks.length ≤ cfg.maxActiveBlocks ∧
    (∀ b ∈ plan.activeBlocks, b * cfg.blockSize < plan.kvSeqLen + plan.batchTokens) ∧
    (∀ i j, (hi : i < plan.treeMask.length) → (hj : j < (plan.treeMask[i]).length) →
      j > i → (plan.treeMask[i])[j] = false) := by
  obtain ⟨_, hLayer, hLo, hHi, hKv, hNonempty, hLen, _, hRange, _, hCausal, hplan⟩ :=
    plan_shape cfg layerIdx batchTokens kvSeqLen activeBlocks treeMask plan h
  subst hplan
  refine ⟨hLayer, hLo, hHi, hKv, hNonempty, hLen, ?_, ?_⟩
  · intro b hb
    rw [qsaBlocksInRange, List.all_eq_true] at hRange
    have : decide (b * cfg.blockSize < kvSeqLen + batchTokens) = true := hRange b hb
    simpa [decide_eq_true_eq] using this
  · intro i j hi hj hgt
    rw [qsaMaskCausal, List.all_eq_true] at hCausal
    have hgot := hCausal i (List.mem_range.mpr hi)
    have hsome : treeMask[i]? = some (treeMask[i]) := List.getElem?_eq_getElem hi
    rw [hsome] at hgot
    exact qsaRowCausal_future (treeMask[i]) i j hgot hj hgt

/-! ## Concrete Qwen4 geometry -/

/-- 10 QSA layers, 16 Q heads, 2 KV heads (GQA group 8), `headDim = 256`, `ropeDim = 64`.
    Block-4, top-512 (`128` blocks). Inside 8 MB (`3.75 MB` used):
    1 MB Q+gate (`≥ 64 * 16 * 256 * 4 = 1048576`), 128 KiB new K/V (`≥ 64 * 2 * 256 * 4 = 131072`),
    2 MB scratch (`≥ 64 * 4 * 128 * 4 + 64 * (256 + 2) * 4 + 4 * 2 * 256 * 4 = 205312`),
    512 KiB attention output (`= 64 * 16 * 256 * 2`). -/
def qwen4QsaCfg : QsaVtcmConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    qAndGateBase := 0
    qAndGateBytes := 1024 * 1024
    kvNewBase := 1024 * 1024
    kvNewBytes := 128 * 1024
    scratchBase := 1024 * 1024 + 128 * 1024
    scratchBytes := 2 * 1024 * 1024
    attnOutBase := 3 * 1024 * 1024 + 128 * 1024
    attnOutBytes := 512 * 1024
    numLayers := 10
    numQHeads := 16
    numKvHeads := 2
    headDim := 256
    ropeDim := 64
    blockSize := 4
    maxActiveBlocks := 128
    maxBatchTokens := 64
    maxKvSeqLen := 1048576 }

theorem qwen4QsaCfg_valid : qwen4QsaCfg.valid := by
  decide

/-- Sequential 4-token prefill tile. Query `i` sees keys `0..i`. -/
def qsaSeqMask4 : List (List Bool) :=
  [ [true, false, false, false]
  , [true, true, false, false]
  , [true, true, true, false]
  , [true, true, true, true] ]

/-- `M = 4` MTP tree. Tokens 1 and 2 branch from 0, so they do not see each other.
    Token 3 continues from 2 and sees `{0, 2, 3}`. -/
def qsaMtpMask4 : List (List Bool) :=
  [ [true, false, false, false]
  , [true, true, false, false]
  , [true, false, true, false]
  , [true, false, true, true] ]

/-- Two selected blocks of a short cache. Both start inside `kvSeqLen + batchTokens`. -/
def qsaActive2 : List Nat := [0, 2]

theorem qwen4_qsa_seq_trace :
    ∃ plan, planQsaStep qwen4QsaCfg 0 4 8 qsaActive2 qsaSeqMask4 = some plan ∧
      plan.batchTokens = 4 ∧ plan.layerIdx = 0 ∧
      plan.activeBlocks = qsaActive2 ∧ plan.treeMask = qsaSeqMask4 := by
  refine ⟨{
      layerIdx := 0, batchTokens := 4, kvSeqLen := 8
      activeBlocks := qsaActive2, treeMask := qsaSeqMask4 }, ?_, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide
  · decide

theorem qwen4_qsa_mtp4_trace :
    ∃ plan, planQsaStep qwen4QsaCfg 9 4 16 qsaActive2 qsaMtpMask4 = some plan ∧
      plan.batchTokens = 4 ∧ plan.layerIdx = 9 ∧
      plan.treeMask = qsaMtpMask4 := by
  refine ⟨{
      layerIdx := 9, batchTokens := 4, kvSeqLen := 16
      activeBlocks := qsaActive2, treeMask := qsaMtpMask4 }, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide

/-! ## Mutant refutations -/

/-- `kv_new` starts inside `q_and_gate`. -/
def overlappingQsaMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with kvNewBase := 512 * 1024 }

theorem overlappingQsaMutant_refuted : ¬overlappingQsaMutant.valid := by
  decide

/-- Q+gate is 512 KiB, under `64 * 16 * 256 * 4 = 1048576`. -/
def undersizedQAndGateMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with qAndGateBytes := 512 * 1024 }

theorem undersizedQAndGateMutant_refuted : ¬undersizedQAndGateMutant.valid := by
  decide

/-- New K/V is 64 KiB, under `64 * 2 * 256 * 4 = 131072`. -/
def undersizedKvNewMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with kvNewBytes := 64 * 1024 }

theorem undersizedKvNewMutant_refuted : ¬undersizedKvNewMutant.valid := by
  decide

/-- Scratch is 128 KiB, under `205312`. -/
def undersizedQsaScratchMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with scratchBytes := 128 * 1024 }

theorem undersizedQsaScratchMutant_refuted : ¬undersizedQsaScratchMutant.valid := by
  decide

/-- Attention output is 256 KiB, under `64 * 16 * 256 * 2 = 524288`. -/
def undersizedQsaAttnOutMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with attnOutBytes := 256 * 1024 }

theorem undersizedQsaAttnOutMutant_refuted : ¬undersizedQsaAttnOutMutant.valid := by
  decide

/-- 129 blocks is past `maxActiveBlocks = 128`. -/
theorem overActiveBlocksMutant_refuted :
    planQsaStep qwen4QsaCfg 0 1 1024 (List.range 129) [[true]] = none := by
  have hlen : (List.range 129).length = 129 := by simp
  unfold planQsaStep
  simp [hlen, qwen4QsaCfg]

/-- Block 0 is listed twice. -/
theorem duplicateActiveBlockMutant_refuted :
    planQsaStep qwen4QsaCfg 0 1 16 [0, 0] [[true]] = none := by
  decide

/-- Block 4 starts at token 16, past `kvSeqLen + batchTokens = 12`. -/
theorem outOfRangeActiveBlockMutant_refuted :
    planQsaStep qwen4QsaCfg 0 4 8 [4] qsaSeqMask4 = none := by
  decide

/-- Query 0 sees key 1. -/
theorem nonCausalTreeMaskMutant_refuted :
    planQsaStep qwen4QsaCfg 0 2 8 [0] [[true, true], [true, true]] = none := by
  decide

/-- Layer 10 is past the 10 QSA layers (`0..9`). -/
theorem qsaLayerPastEndMutant_refuted :
    planQsaStep qwen4QsaCfg 10 1 8 [0] [[true]] = none := by
  decide

/-- `kvSeqLen + batchTokens = 1048577` is past `maxKvSeqLen`. -/
theorem kvPlusBatchPastMaxMutant_refuted :
    planQsaStep qwen4QsaCfg 0 1 (1048576) [0] [[true]] = none := by
  decide

/-- An empty active-block list would make the online softmax divide by `l = 0`. -/
theorem emptyActiveBlocksMutant_refuted :
    planQsaStep qwen4QsaCfg 0 1 8 [] [[true]] = none := by
  decide

end LeanInfer.Proofs
