import LeanInfer.Contracts.VtcmMoe

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# VTCM MoE ping-pong safety

A valid `MoePingPongConfig` keeps slot A, slot B, and the activation scratch pairwise disjoint
and inside the 8 MB VTCM. Every overlapped step of `buildMoePingPongSchedule` computes from one
slot while DMA fills the other, every listed expert is computed once in order, and every compute
waits on the DMA channel that owns its slot.
-/

theorem vtcm_regions_disjoint (cfg : MoePingPongConfig) (h : cfg.valid) :
    MoeRegion.disjoint cfg.slotA cfg.slotB ∧
    MoeRegion.disjoint cfg.slotA cfg.actScratch ∧
    MoeRegion.disjoint cfg.slotB cfg.actScratch ∧
    MoeRegion.fits cfg.slotA cfg.vtcmTotalBytes ∧
    MoeRegion.fits cfg.slotB cfg.vtcmTotalBytes ∧
    MoeRegion.fits cfg.actScratch cfg.vtcmTotalBytes := by
  unfold MoePingPongConfig.valid at h
  obtain ⟨_, _, hA, hB, hAct, hAB, hAAct, hBAct, _⟩ := h
  exact ⟨hAB, hAAct, hBAct, hA, hB, hAct⟩

private theorem slotOf_ne (cfg : MoePingPongConfig) (h : cfg.valid) (k : Nat) :
    cfg.slotOf k ≠ cfg.slotOf (k + 1) := by
  have hdisj := (vtcm_regions_disjoint cfg h).1
  have hpos : 0 < cfg.slotBytes := by
    unfold MoePingPongConfig.valid at h
    omega
  unfold MoePingPongConfig.slotOf MoePingPongConfig.slotA MoePingPongConfig.slotB MoeRegion.disjoint
    MoeRegion.endOff at *
  have hk : k % 2 = 0 ∨ k % 2 = 1 := by omega
  rcases hk with hk | hk
  · have hsucc : (k + 1) % 2 = 1 := by omega
    simp only [hk, hsucc, ↓reduceIte] at hdisj ⊢
    intro heq
    have hbase : cfg.slotABase = cfg.slotBBase := by
      simpa using congrArg MoeRegion.base heq
    omega
  · have hsucc : (k + 1) % 2 = 0 := by omega
    simp only [hk, hsucc, ↓reduceIte] at hdisj ⊢
    intro heq
    have hbase : cfg.slotBBase = cfg.slotABase := by
      simpa using congrArg MoeRegion.base heq
    omega

private theorem slotOf_channel (cfg : MoePingPongConfig) (k : Nat) :
    cfg.slotOf k = (if MoePingPongConfig.channelOf k = 0 then cfg.slotA else cfg.slotB) := by
  unfold MoePingPongConfig.slotOf MoePingPongConfig.channelOf
  have hk : k % 2 = 0 ∨ k % 2 = 1 := by omega
  rcases hk with hk | hk <;> simp [hk]

private theorem regions_of_valid (cfg : MoePingPongConfig) (h : cfg.valid) (k : Nat) :
    MoeRegion.disjoint (cfg.slotOf k) (cfg.slotOf (k + 1)) := by
  have hdisj := (vtcm_regions_disjoint cfg h).1
  unfold MoePingPongConfig.slotOf
  have hk : k % 2 = 0 ∨ k % 2 = 1 := by omega
  rcases hk with hk | hk
  · have hsucc : (k + 1) % 2 = 1 := by omega
    simpa [hk, hsucc] using hdisj
  · have hsucc : (k + 1) % 2 = 0 := by omega
    simpa [MoeRegion.disjoint, hk, hsucc] using hdisj.symm

private theorem go_computes (cfg : MoePingPongConfig) :
    ∀ (k : Nat) (ids : List Nat),
      (buildMoePingPongSchedule.go cfg k ids).filterMap (·.compute?) = ids
  | _, [] => by simp [buildMoePingPongSchedule.go]
  | _, [_] => by simp [buildMoePingPongSchedule.go, MoeScheduleStep.epilogue]
  | k, _ :: eNext :: more => by
    simp [buildMoePingPongSchedule.go, MoeScheduleStep.steady, go_computes cfg (k + 1) (eNext :: more)]

private theorem go_hazard (cfg : MoePingPongConfig) (hvalid : cfg.valid) :
    ∀ (k : Nat) (ids : List Nat), ∀ step ∈ buildMoePingPongSchedule.go cfg k ids, ∀ e f,
      step.compute? = some e → step.prefetch? = some f →
      step.computeSlot ≠ step.prefetchSlot ∧
      MoeRegion.disjoint step.computeSlot step.prefetchSlot
  | _, [], _, hmem, _, _, _, _ => by simp [buildMoePingPongSchedule.go] at hmem
  | _, [_], step, hmem, _, _, _, hp => by
    simp [buildMoePingPongSchedule.go, MoeScheduleStep.epilogue] at hmem
    simp [hmem, MoeScheduleStep.epilogue] at hp
  | k, _ :: eNext :: more, step, hmem, e, f, hc, hp => by
    simp only [buildMoePingPongSchedule.go, List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · simp [MoeScheduleStep.steady, hc, hp, slotOf_ne cfg hvalid k, regions_of_valid cfg hvalid k]
    · exact go_hazard cfg hvalid (k + 1) (eNext :: more) step htail e f hc hp

private theorem go_prefetch_mem (cfg : MoePingPongConfig) :
    ∀ (k : Nat) (ids : List Nat), ∀ step ∈ buildMoePingPongSchedule.go cfg k ids, ∀ e,
      step.prefetch? = some e → e ∈ ids
  | _, [], _, hmem, _, _ => by simp [buildMoePingPongSchedule.go] at hmem
  | _, [_], step, hmem, _, hp => by
    simp [buildMoePingPongSchedule.go, MoeScheduleStep.epilogue] at hmem
    simp [hmem, MoeScheduleStep.epilogue] at hp
  | k, _ :: eNext :: more, step, hmem, e, hp => by
    simp only [buildMoePingPongSchedule.go, List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · simp [MoeScheduleStep.steady] at hp
      cases hp
      simp
    · have hmem' := go_prefetch_mem cfg (k + 1) (eNext :: more) step htail e hp
      simp [hmem']

private theorem go_wait_slot (cfg : MoePingPongConfig) :
    ∀ (k : Nat) (ids : List Nat), ∀ step ∈ buildMoePingPongSchedule.go cfg k ids, ∀ e,
      step.compute? = some e →
      step.computeSlot = (if step.waitChannel = 0 then cfg.slotA else cfg.slotB)
  | _, [], _, hmem, _, _ => by simp [buildMoePingPongSchedule.go] at hmem
  | k, [_], step, hmem, _, hc => by
    simp only [buildMoePingPongSchedule.go, List.mem_singleton] at hmem
    subst hmem
    simp only [MoeScheduleStep.epilogue] at hc ⊢
    exact slotOf_channel cfg k
  | k, _ :: eNext :: more, step, hmem, e, hc => by
    simp only [buildMoePingPongSchedule.go, List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · simp only [MoeScheduleStep.steady] at hc ⊢
      exact slotOf_channel cfg k
    · exact go_wait_slot cfg (k + 1) (eNext :: more) step htail e hc

private theorem schedule_shape (cfg : MoePingPongConfig) (ids : List Nat)
    (steps : List MoeScheduleStep)
    (h : buildMoePingPongSchedule cfg ids = some steps) :
    cfg.valid ∧ ids ≠ [] ∧
      ∃ e0 rest, ids = e0 :: rest ∧
        steps = MoeScheduleStep.prologue cfg e0 :: buildMoePingPongSchedule.go cfg 0 ids := by
  unfold buildMoePingPongSchedule at h
  split at h
  · rename_i hok
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    cases ids with
    | nil => simp at h
    | cons e0 rest =>
      simp only [List.length_cons] at hok
      cases h
      exact ⟨hok.1.1.1, by simp, e0, rest, rfl, rfl⟩
  · cases h

/-- Every overlapped step computes from one slot and prefetches into the other. -/
theorem pingpong_no_dma_compute_hazard (cfg : MoePingPongConfig) (expertIds : List Nat)
    (steps : List MoeScheduleStep) (h : buildMoePingPongSchedule cfg expertIds = some steps) :
    ∀ step ∈ steps, ∀ _e _f,
      step.compute? = some _e → step.prefetch? = some _f →
      step.computeSlot ≠ step.prefetchSlot ∧
      MoeRegion.disjoint step.computeSlot step.prefetchSlot := by
  obtain ⟨hvalid, _, e0, rest, hids, hsteps⟩ := schedule_shape cfg expertIds steps h
  subst hids
  subst hsteps
  intro step hmem e f hc hp
  simp only [List.mem_cons] at hmem
  rcases hmem with rfl | htail
  · simp [MoeScheduleStep.prologue] at hc
  · exact go_hazard cfg hvalid 0 (e0 :: rest) step htail e f hc hp

/-- `expertIds` (valid, length `topK`) is computed once, in order. Every DMA names an expert from
    that list, and every compute waits on the channel that owns its slot before reading it. -/
theorem schedule_covers_all_experts (cfg : MoePingPongConfig) (expertIds : List Nat)
    (steps : List MoeScheduleStep)
    (h : buildMoePingPongSchedule cfg expertIds = some steps) :
    steps.filterMap (·.compute?) = expertIds ∧
    (∀ step ∈ steps, ∀ e, step.prefetch? = some e → e ∈ expertIds) ∧
    (∀ step ∈ steps, ∀ e, step.compute? = some e →
      step.computeSlot = (if step.waitChannel = 0 then cfg.slotA else cfg.slotB)) := by
  obtain ⟨_, _, e0, rest, hids, hsteps⟩ := schedule_shape cfg expertIds steps h
  subst hids
  subst hsteps
  refine ⟨?_, ?_, ?_⟩
  · simp [MoeScheduleStep.prologue, go_computes cfg 0 (e0 :: rest)]
  · intro step hmem e hp
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · simp [MoeScheduleStep.prologue] at hp
      cases hp
      exact List.Mem.head _
    · exact go_prefetch_mem cfg 0 (e0 :: rest) step htail e hp
  · intro step hmem e hc
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · simp [MoeScheduleStep.prologue] at hc
    · exact go_wait_slot cfg 0 (e0 :: rest) step htail e hc

/-! ## Concrete Qwen4 geometry -/

/-- 8 MB VTCM, two 2 MB slots, 4 MB activation scratch, 256 experts, top-8, batch 8.
    `expertWeightBytes` is the 128 B alignment unit; the packed expert must only fit the slot. -/
def qwen4MoeCfg : MoePingPongConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    slotABase := 0
    slotBBase := 2 * 1024 * 1024
    slotBytes := 2 * 1024 * 1024
    actScratchBase := 4 * 1024 * 1024
    actScratchBytes := 4 * 1024 * 1024
    numExperts := 256
    topK := 8
    maxBatchTokens := 8
    expertWeightBytes := 128 }

def qwen4ExpertIds : List Nat := [0, 3, 7, 11, 19, 40, 100, 255]

theorem qwen4MoeCfg_valid : qwen4MoeCfg.valid := by
  decide

theorem qwen4_schedule_trace :
    ∃ steps, buildMoePingPongSchedule qwen4MoeCfg qwen4ExpertIds = some steps ∧
      steps.filterMap (·.compute?) = qwen4ExpertIds ∧
      steps.length = qwen4MoeCfg.topK + 1 ∧
      (steps.getLast? >>= (·.prefetch?)) = none := by
  refine ⟨
    MoeScheduleStep.prologue qwen4MoeCfg 0 ::
      buildMoePingPongSchedule.go qwen4MoeCfg 0 qwen4ExpertIds, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide

/-! ## Mutant refutations -/

/-- Slot B starts inside slot A. -/
def overlappingSlotsMutant : MoePingPongConfig :=
  { qwen4MoeCfg with slotBBase := 1024 * 1024 }

theorem overlappingSlotsMutant_refuted : ¬overlappingSlotsMutant.valid := by
  decide

/-- Packed expert weights do not fit in one 2 MB slot. -/
def overweightExpertMutant : MoePingPongConfig :=
  { qwen4MoeCfg with expertWeightBytes := 2 * 1024 * 1024 + 128 }

theorem overweightExpertMutant_refuted : ¬overweightExpertMutant.valid := by
  decide

/-- Slot A is not 128-byte aligned. -/
def unalignedSlotMutant : MoePingPongConfig :=
  { qwen4MoeCfg with slotABase := 64 }

theorem unalignedSlotMutant_refuted : ¬unalignedSlotMutant.valid := by
  decide

/-- `topK = 0` is not a schedule. -/
def zeroTopKMutant : MoePingPongConfig :=
  { qwen4MoeCfg with topK := 0 }

theorem zeroTopKMutant_refuted : ¬zeroTopKMutant.valid ∧
    buildMoePingPongSchedule zeroTopKMutant [] = none := by
  decide

/-- A batch of 9 exceeds the cap of 8. -/
def batchNineMutant : MoePingPongConfig :=
  { qwen4MoeCfg with maxBatchTokens := 9 }

theorem batchNineMutant_refuted : ¬batchNineMutant.valid := by
  decide

/-- The same expert twice is not a schedule, even when `cfg` is valid and the length is `topK`. -/
theorem duplicateExpertIds_refuted :
    buildMoePingPongSchedule qwen4MoeCfg [0, 0, 2, 3, 4, 5, 6, 7] = none := by
  decide

end LeanInfer.Proofs
