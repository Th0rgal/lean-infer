import LeanInfer.Contracts.Doorbell

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# Doorbell safety

Every transition preserves `DoorbellInvariant`. The host and the CDSP never both have write
permission, the sequence gap is at most one, and staging stays 4096-byte aligned. Each rejection
below is a concrete state, not a stub: double-submit, `batchTokens ∈ {0, 9}`, a VA offset at
`2^31`, an unaligned staging window, and a completion whose `seq` is not `hostSeq`.
-/

/-- A config that satisfies every numeric bound (4 VA banks, 64 MiB bank cap, 1 MiB staging at a
    page-aligned base, 8-token batches). -/
def doorbellCfgOk : DoorbellConfig :=
  { numVaBanks := 4
    bankByteCap := 64 * 1024 * 1024
    engramStagingBase := 4096
    engramStagingBytes := 1024 * 1024
    maxBatchTokens := 8 }

theorem doorbellCfgOk_valid : doorbellCfgOk.valid := by
  decide

/-- One legal step: bank 0, page-aligned offset, one token, 4096 B of staging. -/
def doorbellCmdOk : StepCmd :=
  { layerStart := 0, layerCount := 1, batchTokens := 1
    vaBankIdx := 0, vaBankOffset := 0, engramByteLen := 4096 }

theorem doorbellCmdOk_bounded : StepCmd.bounded doorbellCfgOk doorbellCmdOk := by
  decide

theorem init_invariant (cfg : DoorbellConfig) (h : cfg.valid) :
    DoorbellInvariant cfg DoorbellState.init := by
  refine ⟨h, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · intro cmd hc
    simp [DoorbellState.init] at hc

private theorem submit_seq (cfg : DoorbellConfig) (s : DoorbellState) (cmd : StepCmd)
    (s' : DoorbellState) (h : submitStep cfg s cmd = some s') :
    s.phase = .idle ∧ StepCmd.bounded cfg cmd ∧
      s'.phase = .inFlight ∧ s'.hostSeq = s.hostSeq + 1 ∧ s'.cdspSeq = s.cdspSeq ∧
      s'.lastCmd? = some cmd := by
  cases hphase : s.phase
  case idle =>
    simp only [submitStep, hphase] at h
    by_cases hb : StepCmd.bounded cfg cmd
    · simp only [hb, decide_true] at h
      cases h
      simp [hb]
    · simp [hb] at h
  all_goals
    simp [submitStep, hphase] at h

theorem submitStep_preserves_invariant (cfg : DoorbellConfig) (s : DoorbellState) (cmd : StepCmd)
    (s' : DoorbellState) (hinv : DoorbellInvariant cfg s) (h : submitStep cfg s cmd = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨hphase, hbound, hph', hhost, hcdsp, hlast⟩ := submit_seq cfg s cmd s' h
  obtain ⟨hvalid, _, _, hph, _⟩ := hinv
  have hidle : s.hostSeq = s.cdspSeq := by
    unfold phaseConsistent at hph
    simp [hphase] at hph
    exact hph.1
  refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
  · rw [hhost, hcdsp]; omega
  · rw [hhost, hcdsp]; omega
  · unfold phaseConsistent
    rw [hph', hhost, hcdsp, hidle]
    simp [hlast]
  · intro c hc
    rw [hlast] at hc
    cases hc
    exact hbound

private theorem complete_seq (s : DoorbellState) (done : StepCompletion) (s' : DoorbellState)
    (h : completeStep s done = some s') :
    s.phase = .inFlight ∧ done.seq = s.hostSeq ∧
      s'.phase = .idle ∧ s'.hostSeq = s.hostSeq ∧ s'.cdspSeq = s.cdspSeq + 1 ∧ s'.lastCmd? = none := by
  cases hphase : s.phase
  case inFlight =>
    simp only [completeStep, hphase] at h
    by_cases hseq : done.seq = s.hostSeq
    · simp only [hseq, ite_true] at h
      cases h
      simp [hseq]
    · simp [hseq] at h
  all_goals
    simp [completeStep, hphase] at h

theorem completeStep_preserves_invariant (cfg : DoorbellConfig) (s : DoorbellState)
    (done : StepCompletion) (s' : DoorbellState)
    (hinv : DoorbellInvariant cfg s) (h : completeStep s done = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨hphase, _, hph', hhost, hcdsp, hlast⟩ := complete_seq s done s' h
  obtain ⟨hvalid, _, _, hph, _⟩ := hinv
  have hflight : s.hostSeq = s.cdspSeq + 1 := by
    unfold phaseConsistent at hph
    simp [hphase] at hph
    exact hph.1
  refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
  · rw [hhost, hcdsp, hflight]; omega
  · rw [hhost, hcdsp, hflight]; omega
  · unfold phaseConsistent
    rw [hph', hhost, hcdsp, hflight]
    simp [hlast]
  · intro c hc
    rw [hlast] at hc
    cases hc

theorem requestShutdown_preserves_invariant (cfg : DoorbellConfig) (s s' : DoorbellState)
    (hinv : DoorbellInvariant cfg s) (h : requestShutdown s = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨hvalid, hle, hgap, hph, hcmd⟩ := hinv
  unfold requestShutdown at h
  cases hphase : s.phase <;> simp [hphase] at h
  · cases h
    have hidle : s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none := by
      unfold phaseConsistent at hph
      simp [hphase] at hph
      exact hph
    refine ⟨hvalid, hle, hgap, ?_, hcmd⟩
    · unfold phaseConsistent
      simp [hidle.1, hidle.2]
  · cases h
    have hflight : s.hostSeq = s.cdspSeq + 1 ∧ s.lastCmd?.isSome = true := by
      unfold phaseConsistent at hph
      simp [hphase] at hph
      exact hph
    refine ⟨hvalid, hle, hgap, ?_, hcmd⟩
    · unfold phaseConsistent
      simp [hflight.1, hflight.2]

theorem ackShutdown_preserves_invariant (cfg : DoorbellConfig) (s s' : DoorbellState)
    (hinv : DoorbellInvariant cfg s) (h : ackShutdown s = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨hvalid, hle, hgap, hph, hcmd⟩ := hinv
  unfold ackShutdown at h
  cases hphase : s.phase <;> simp [hphase] at h
  · cases h
    have hgap' : s.hostSeq ≤ s.cdspSeq + 1 := hgap
    refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
    · show s.hostSeq ≤ s.hostSeq; exact Nat.le_refl _
    · show s.hostSeq ≤ s.hostSeq + 1; exact Nat.le_succ _
    · unfold phaseConsistent; simp
    · intro cmd hc; simp at hc
  · cases h
    exact ⟨hvalid, hle, hgap, hph, hcmd⟩

theorem resetIdle_preserves_invariant (cfg : DoorbellConfig) (s s' : DoorbellState)
    (hinv : DoorbellInvariant cfg s) (h : resetIdle s = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨hvalid, hle, hgap, _, hcmd⟩ := hinv
  cases hphase : s.phase
  case stopped =>
    simp only [resetIdle, hphase] at h
    by_cases hcond : s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none
    · simp only [hcond] at h
      cases h
      obtain ⟨hseq, hnone⟩ := hcond
      refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
      · show s.cdspSeq ≤ s.cdspSeq; exact Nat.le_refl _
      · show s.cdspSeq ≤ s.cdspSeq + 1; exact Nat.le_succ _
      · unfold phaseConsistent
        simp
      · intro cmd hc
        simp at hc
    · simp [hcond] at h
  all_goals
    simp [resetIdle, hphase] at h

theorem mutual_exclusion_write (s : DoorbellState) :
    (hostCanWrite s → ¬ cdspCanWrite s) ∧ (cdspCanWrite s → ¬ hostCanWrite s) := by
  constructor
  · intro hh hc
    simp [hostCanWrite, cdspCanWrite] at hh hc
    simp [hh] at hc
  · intro hc hh
    simp [hostCanWrite, cdspCanWrite] at hh hc
    simp [hc] at hh

theorem inflight_bounded (cfg : DoorbellConfig) (s : DoorbellState)
    (h : DoorbellInvariant cfg s) : s.hostSeq - s.cdspSeq ≤ 1 := by
  obtain ⟨_, _, hgap, _, _⟩ := h
  omega

theorem engram_staging_aligned (cfg : DoorbellConfig) (s : DoorbellState)
    (h : DoorbellInvariant cfg s) :
    cfg.engramStagingBase % 4096 = 0 ∧ cfg.engramStagingBytes % 4096 = 0 := by
  obtain ⟨hvalid, _, _, _, _⟩ := h
  unfold DoorbellConfig.valid doorbellPageAlign at hvalid
  exact ⟨hvalid.2.2.2.1, hvalid.2.2.2.2.1⟩

/-! ## Reachable positive trace -/

/-- `init` accepts `doorbellCmdOk` and the resulting slot is in flight at sequences `(1, 0)`. -/
theorem submit_ok_trace :
    submitStep doorbellCfgOk DoorbellState.init doorbellCmdOk =
      some { phase := .inFlight, hostSeq := 1, cdspSeq := 0, lastCmd? := some doorbellCmdOk } := by
  decide

/-! ## Rejected mutants -/

/-- A second submit while a step is in flight is refused. -/
def doubleSubmitState : DoorbellState :=
  { phase := .inFlight, hostSeq := 1, cdspSeq := 0, lastCmd? := some doorbellCmdOk }

theorem doubleSubmit_rejected :
    submitStep doorbellCfgOk doubleSubmitState doorbellCmdOk = none := by
  decide

theorem batchTokens_zero_rejected :
    submitStep doorbellCfgOk DoorbellState.init { doorbellCmdOk with batchTokens := 0 } = none := by
  decide

theorem batchTokens_nine_rejected :
    submitStep doorbellCfgOk DoorbellState.init { doorbellCmdOk with batchTokens := 9 } = none := by
  decide

theorem vaBankOffset_i32_rejected :
    submitStep doorbellCfgOk DoorbellState.init
      { doorbellCmdOk with vaBankOffset := doorbellI32Bound } = none := by
  decide

/-- Staging window whose base is not a multiple of 4096. -/
def unalignedStagingCfg : DoorbellConfig :=
  { doorbellCfgOk with engramStagingBase := 100 }

theorem unalignedStaging_not_valid : ¬ unalignedStagingCfg.valid := by
  decide

theorem unalignedStaging_not_invariant (s : DoorbellState) :
    ¬ DoorbellInvariant unalignedStagingCfg s := by
  intro h
  exact unalignedStaging_not_valid h.1

/-- Completion carrying the wrong sequence (the CDSP sequence, not the host sequence). -/
theorem mismatchedSeq_rejected :
    completeStep doubleSubmitState { seq := doubleSubmitState.cdspSeq, status := 0, tokensEmitted := 1 } =
      none := by
  decide

/-- Same slot, right sequence: the completion is accepted and returns the slot to idle. -/
theorem matchedSeq_accepted :
    completeStep doubleSubmitState { seq := doubleSubmitState.hostSeq, status := 0, tokensEmitted := 1 } =
      some { phase := .idle, hostSeq := 1, cdspSeq := 1, lastCmd? := none } := by
  decide

end LeanInfer.Proofs
