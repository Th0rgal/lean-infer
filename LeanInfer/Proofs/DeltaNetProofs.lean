import LeanInfer.Contracts.DeltaNet

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# VTCM Gated DeltaNet safety

A valid `DeltaNetVtcmConfig` keeps the 1 MB recurrent state, the `conv1d` ring, the QKV scratch,
and the attention output pairwise disjoint, 128 B aligned, and inside the 8 MB VTCM. Every chunk
accepted by `planDeltaNetChunk` is causal: token `i` never reads a future parent.
-/

theorem deltanet_vtcm_regions_disjoint (cfg : DeltaNetVtcmConfig) (h : cfg.valid) :
    DeltaNetRegion.disjoint cfg.state cfg.convState ∧
    DeltaNetRegion.disjoint cfg.state cfg.qkvScratch ∧
    DeltaNetRegion.disjoint cfg.state cfg.attnOut ∧
    DeltaNetRegion.disjoint cfg.convState cfg.qkvScratch ∧
    DeltaNetRegion.disjoint cfg.convState cfg.attnOut ∧
    DeltaNetRegion.disjoint cfg.qkvScratch cfg.attnOut ∧
    DeltaNetRegion.fits cfg.state cfg.vtcmTotalBytes ∧
    DeltaNetRegion.fits cfg.convState cfg.vtcmTotalBytes ∧
    DeltaNetRegion.fits cfg.qkvScratch cfg.vtcmTotalBytes ∧
    DeltaNetRegion.fits cfg.attnOut cfg.vtcmTotalBytes := by
  unfold DeltaNetVtcmConfig.valid at h
  obtain ⟨_, _, _, hS, hC, hQ, hA, hSC, hSQ, hSA, hCQ, hCA, hQA, _⟩ := h
  exact ⟨hSC, hSQ, hSA, hCQ, hCA, hQA, hS, hC, hQ, hA⟩

theorem deltanet_state_fits_1mb (cfg : DeltaNetVtcmConfig) (h : cfg.valid) :
    stateMinBytes cfg ≤ cfg.stateBytes ∧
    convStateMinBytes cfg ≤ cfg.convStateBytes ∧
    qkvScratchMinBytes cfg ≤ cfg.qkvScratchBytes ∧
    attnOutMinBytes cfg ≤ cfg.attnOutBytes ∧
    cfg.stateBytes = 1024 * 1024 := by
  unfold DeltaNetVtcmConfig.valid at h
  obtain ⟨_, _, hBytes, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hS, hC, hQ, hA⟩ := h
  exact ⟨hS, hC, hQ, hA, hBytes⟩

private theorem plan_shape (cfg : DeltaNetVtcmConfig) (layerIdx : Nat) (parents : List Nat)
    (plan : DeltaNetChunkPlan)
    (h : planDeltaNetChunk cfg layerIdx parents = some plan) :
    cfg.valid ∧ layerIdx < cfg.numLayers ∧ 1 ≤ parents.length ∧
      parents.length ≤ cfg.maxChunkTokens ∧
      (mtpTreeOf parents).causal ∧
      plan = { chunkTokens := parents.length, treeParentIdx := parents, layerIdx := layerIdx } := by
  unfold planDeltaNetChunk at h
  split at h
  · rename_i hok
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
    cases h
    exact ⟨hok.1.1.1.1, hok.1.1.1.2, hok.1.1.2, hok.1.2, hok.2, rfl⟩
  · cases h

theorem deltanet_plan_causal (cfg : DeltaNetVtcmConfig) (layerIdx : Nat) (parents : List Nat)
    (plan : DeltaNetChunkPlan)
    (h : planDeltaNetChunk cfg layerIdx parents = some plan) :
    1 ≤ plan.chunkTokens ∧ plan.chunkTokens ≤ cfg.maxChunkTokens ∧
    plan.layerIdx < cfg.numLayers ∧
    plan.treeParentIdx.length = plan.chunkTokens ∧
    ∀ i, i < plan.treeParentIdx.length → plan.treeParentIdx[i]! ≤ i := by
  obtain ⟨_, hLayer, hLo, hHi, hCausal, hplan⟩ := plan_shape cfg layerIdx parents plan h
  subst hplan
  obtain ⟨hlen, hparent⟩ := hCausal
  exact ⟨hLo, hHi, hLayer, hlen, hparent⟩

/-! ## Concrete Qwen4 geometry -/

/-- 30 Gated DeltaNet layers, 32 value heads, 16 QK heads (GQA group 2), `headDim = 128`.
    BF16 state is `32 * 128 * 128 * 2 = 1048576`, exactly the pinned 1 MB.
    `pp512` runs as `8 × 64`-token chunks. Inside 8 MB (`3.56 MB` used):
    1 MB state, 64 KiB `conv_state` (`≥ 49152`), 2 MB `qkv_z_ab` (`≥ 64 * 24704`),
    512 KiB `attn_out` (`= 64 * 8192`). -/
def qwen4DeltaNetCfg : DeltaNetVtcmConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    stateBase := 0
    stateBytes := 1024 * 1024
    convStateBase := 1024 * 1024
    convStateBytes := 64 * 1024
    qkvScratchBase := 1024 * 1024 + 64 * 1024
    qkvScratchBytes := 2 * 1024 * 1024
    attnOutBase := 3 * 1024 * 1024 + 64 * 1024
    attnOutBytes := 512 * 1024
    numLayers := 30
    numValHeads := 32
    numQkHeads := 16
    headDim := 128
    maxChunkTokens := 64
    convKernelSize := 4 }

theorem qwen4DeltaNetCfg_valid : qwen4DeltaNetCfg.valid := by
  decide

/-- Sequential `pp512` prefill, one 64-token tile of the `8 × 64` schedule.
    Token `i` reads the state it is about to extend (`treeParentIdx[i] = i`). -/
def pp512Parents : List Nat :=
  List.range 64

/-- `M = 4` MTP tree. Tokens 1 and 2 branch from 0; token 3 continues from 2. Every parent is `≤ i`. -/
def mtp4Parents : List Nat :=
  [0, 0, 0, 2]

theorem qwen4_pp512_trace :
    ∃ plan, planDeltaNetChunk qwen4DeltaNetCfg 0 pp512Parents = some plan ∧
      plan.chunkTokens = 64 ∧ plan.chunkTokens ≤ qwen4DeltaNetCfg.maxChunkTokens ∧
      plan.layerIdx = 0 ∧
      plan.treeParentIdx = pp512Parents := by
  refine ⟨{ chunkTokens := 64, treeParentIdx := pp512Parents, layerIdx := 0 }, ?_, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide
  · decide

theorem qwen4_mtp4_trace :
    ∃ plan, planDeltaNetChunk qwen4DeltaNetCfg 29 mtp4Parents = some plan ∧
      plan.chunkTokens = 4 ∧ plan.layerIdx = 29 ∧
      plan.treeParentIdx = mtp4Parents := by
  refine ⟨{ chunkTokens := 4, treeParentIdx := mtp4Parents, layerIdx := 29 }, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide

/-! ## Mutant refutations -/

/-- `conv_state` starts inside the pinned state. -/
def overlappingStateConvMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with convStateBase := 512 * 1024 }

theorem overlappingStateConvMutant_refuted : ¬overlappingStateConvMutant.valid := by
  decide

/-- The state base is not 128-byte aligned. -/
def unalignedStateMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with stateBase := 64 }

theorem unalignedStateMutant_refuted : ¬unalignedStateMutant.valid := by
  decide

/-- 64 value heads of `headDim = 128` need `2 MB` of BF16 state; the pin is `1 MB`. -/
def stateTooSmallMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with numValHeads := 64 }

theorem stateTooSmallMutant_refuted : ¬stateTooSmallMutant.valid := by
  decide

/-- `conv_state` is 32 KiB, under the BF16 ring `49152`. -/
def undersizedConvMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with convStateBytes := 32 * 1024 }

theorem undersizedConvMutant_refuted : ¬undersizedConvMutant.valid := by
  decide

/-- `qkv_z_ab` is 1 MB, under `64 * 24704 = 1581056`. -/
def undersizedQkvMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with qkvScratchBytes := 1024 * 1024 }

theorem undersizedQkvMutant_refuted : ¬undersizedQkvMutant.valid := by
  decide

/-- `attn_out` is 256 KiB, under `64 * 8192 = 524288`. -/
def undersizedAttnOutMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with attnOutBytes := 256 * 1024 }

theorem undersizedAttnOutMutant_refuted : ¬undersizedAttnOutMutant.valid := by
  decide

/-- Token 1 names parent 2, which has not been written yet. -/
theorem futureParentMutant_refuted :
    planDeltaNetChunk qwen4DeltaNetCfg 0 [0, 2] = none := by
  decide

/-- An empty chunk is not a schedule. -/
theorem zeroChunkMutant_refuted :
    planDeltaNetChunk qwen4DeltaNetCfg 0 [] = none := by
  decide

/-- Layer 30 is past the 30 Gated DeltaNet layers (`0..29`). -/
theorem layerPastEndMutant_refuted :
    planDeltaNetChunk qwen4DeltaNetCfg 30 [0] = none := by
  decide

end LeanInfer.Proofs
