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

/-- A config that satisfies every numeric bound (40 layers, 4 VA banks, 64 MiB bank cap, 1 MiB
    staging at a page-aligned base, 8-token batches). -/
def doorbellCfgOk : DoorbellConfig :=
  { numLayers := 40
    numVaBanks := 4
    bankByteCap := 64 * 1024 * 1024
    engramStagingBase := 4096
    engramStagingBytes := 1024 * 1024
    maxBatchTokens := 8 }

theorem doorbellCfgOk_valid : doorbellCfgOk.valid := by
  decide

/-- One legal step: bank 0, page-aligned offset, one token, 4096 B of staging. -/
def doorbellCmdOk : StepCmd :=
  { layerStart := 0, layerCount := 1, batchTokens := 1
    vaBankIdx := 0, vaBankOffset := 0, vaBankByteLen := 4096, engramByteLen := 4096 }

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
    ∃ (cmd : StepCmd), s.lastCmd? = some cmd ∧ done.seq = s.hostSeq ∧
      done.tokensEmitted ≤ cmd.batchTokens ∧ (done.status = 0 ∨ done.tokensEmitted = 0) ∧
      s'.hostSeq = s.hostSeq ∧ s'.cdspSeq = s.cdspSeq + 1 ∧ s'.lastCmd? = none ∧
      ((s.phase = .inFlight ∧ s'.phase = .idle) ∨
        (s.phase = .draining ∧ s.hostSeq = s.cdspSeq + 1 ∧ s'.phase = .draining)) := by
  match hlast : s.lastCmd? with
  | none =>
    simp [completeStep, hlast] at h
  | some cmd =>
    by_cases hok : done.seq = s.hostSeq ∧ done.tokensEmitted ≤ cmd.batchTokens ∧
        (done.status = 0 ∨ done.tokensEmitted = 0)
    · match hphase : s.phase with
      | .inFlight =>
        have hs' :
            ({ phase := .idle, hostSeq := s.hostSeq, cdspSeq := s.cdspSeq + 1, lastCmd? := none } :
              DoorbellState) = s' := by
          simpa [completeStep, hlast, hok, hphase] using h
        refine ⟨cmd, rfl, hok.1, hok.2.1, hok.2.2, ?_, ?_, ?_, Or.inl ⟨rfl, by rw [← hs']⟩⟩
        · rw [← hs']
        · rw [← hs']
        · rw [← hs']
      | .draining =>
        by_cases hgap : s.hostSeq = s.cdspSeq + 1
        · have hs' :
              ({ phase := .draining, hostSeq := s.cdspSeq + 1, cdspSeq := s.cdspSeq + 1,
                  lastCmd? := none } : DoorbellState) = s' := by
            simpa [completeStep, hlast, hok, hphase, hgap] using h
          refine ⟨cmd, rfl, hok.1, hok.2.1, hok.2.2, ?_, ?_, ?_, Or.inr ⟨rfl, hgap, by rw [← hs']⟩⟩
          · rw [← hs']; exact hgap.symm
          · rw [← hs']
          · rw [← hs']
        · simp [completeStep, hlast, hok, hphase, hgap] at h
      | .idle =>
        simp [completeStep, hlast, hok, hphase] at h
      | .stopped =>
        simp [completeStep, hlast, hok, hphase] at h
    · simp [completeStep, hlast, hok] at h

theorem completeStep_preserves_invariant (cfg : DoorbellConfig) (s : DoorbellState)
    (done : StepCompletion) (s' : DoorbellState)
    (hinv : DoorbellInvariant cfg s) (h : completeStep s done = some s') :
    DoorbellInvariant cfg s' := by
  obtain ⟨_, _, _, _, _, hhost, hcdsp, hlast', hwhere⟩ := complete_seq s done s' h
  obtain ⟨hvalid, _, _, hph, _⟩ := hinv
  have hflight : s.hostSeq = s.cdspSeq + 1 := by
    cases hwhere with
    | inl hpair =>
      unfold phaseConsistent at hph
      simp [hpair.1] at hph
      exact hph.1
    | inr htriple =>
      exact htriple.2.1
  refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · unfold phaseConsistent
    cases hwhere with
    | inl hpair =>
      rw [hpair.2, hhost, hcdsp, hflight]
      simp [hlast']
    | inr htriple =>
      rw [htriple.2.2, hhost, hcdsp]
      simp [hlast', hflight]
  · intro c hc
    rw [hlast'] at hc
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
  match hphase : s.phase with
  | .draining =>
    by_cases hquiet : s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none
    · obtain ⟨hseq, hnone⟩ := hquiet
      have hs' :
          ({ phase := .stopped, hostSeq := s.cdspSeq, cdspSeq := s.cdspSeq, lastCmd? := none } :
            DoorbellState) = s' := by
        simpa [ackShutdown, hphase, hseq, hnone] using h
      refine ⟨hvalid, ?_, ?_, ?_, ?_⟩
      · rw [← hs']; exact Nat.le_refl _
      · rw [← hs']; exact Nat.le_succ _
      · unfold phaseConsistent
        rw [← hs']
        exact ⟨rfl, rfl⟩
      · intro cmd hc
        rw [← hs'] at hc
        cases hc
    · simp [ackShutdown, hphase, hquiet] at h
  | .stopped =>
    simp [ackShutdown, hphase] at h
    cases h
    exact ⟨hvalid, hle, hgap, hph, hcmd⟩
  | .idle =>
    simp [ackShutdown, hphase] at h
  | .inFlight =>
    simp [ackShutdown, hphase] at h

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
    simp only [hostCanWrite, cdspCanWrite] at hh hc
    rcases hc with hflight | ⟨hdrain, _⟩
    · simp [hh] at hflight
    · simp [hh] at hdrain
  · intro hc hh
    simp only [hostCanWrite, cdspCanWrite] at hh hc
    rcases hc with hflight | ⟨hdrain, _⟩
    · simp [hflight] at hh
    · simp [hdrain] at hh

theorem inflight_bounded (cfg : DoorbellConfig) (s : DoorbellState)
    (h : DoorbellInvariant cfg s) : s.hostSeq - s.cdspSeq ≤ 1 := by
  obtain ⟨_, _, hgap, _, _⟩ := h
  omega

theorem engram_staging_aligned (cfg : DoorbellConfig) (s : DoorbellState)
    (h : DoorbellInvariant cfg s) :
    cfg.engramStagingBase % 4096 = 0 ∧ cfg.engramStagingBytes % 4096 = 0 := by
  obtain ⟨hvalid, _, _, _, _⟩ := h
  unfold DoorbellConfig.valid doorbellPageAlign at hvalid
  exact ⟨hvalid.2.2.2.2.2.1, hvalid.2.2.2.2.2.2.1⟩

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

/-- Draining with the posted step still outstanding (`hostSeq = cdspSeq + 1`). -/
def drainingOpenState : DoorbellState :=
  { phase := .draining, hostSeq := 1, cdspSeq := 0, lastCmd? := some doorbellCmdOk }

/-- `ackShutdown` refuses a draining slot that still holds an unretired step. -/
theorem ackShutdown_refused_while_step_open :
    ackShutdown drainingOpenState = none := by
  decide

/-- Completing that step stays in `.draining`, retires the command, and then `ackShutdown` stops. -/
theorem complete_while_draining_then_ack :
    completeStep drainingOpenState { seq := 1, status := 0, tokensEmitted := 1 } =
      some { phase := .draining, hostSeq := 1, cdspSeq := 1, lastCmd? := none } ∧
    ackShutdown { phase := .draining, hostSeq := 1, cdspSeq := 1, lastCmd? := none } =
      some { phase := .stopped, hostSeq := 1, cdspSeq := 1, lastCmd? := none } := by
  decide

/-- More tokens than the posted batch allows is refused. -/
theorem tokensEmitted_over_batch_rejected :
    completeStep doubleSubmitState
      { seq := doubleSubmitState.hostSeq, status := 0, tokensEmitted := doorbellCmdOk.batchTokens + 1 } =
      none := by
  decide

/-- A VA span past the bank cap is refused, even when the Engram length itself fits. -/
theorem vaBankSpan_over_cap_rejected :
    submitStep doorbellCfgOk DoorbellState.init
      { doorbellCmdOk with
          vaBankOffset := doorbellCfgOk.bankByteCap
          vaBankByteLen := 1
          engramByteLen := 0 } = none := by
  decide

/-- A layer range past `numLayers` is refused. -/
theorem layerRange_over_numLayers_rejected :
    submitStep doorbellCfgOk DoorbellState.init
      { doorbellCmdOk with layerStart := doorbellCfgOk.numLayers, layerCount := 1 } = none := by
  decide

/-- A batch chosen under the input limit and the corresponding largest
    tile-aligned output strip both fit their separate 256 KiB windows. -/
theorem rpc_batch_windows (cols batch : Nat)
    (positive : 0 < batch) (width : batch ≤ 8) (fits : batch ≤ 65536 / cols) :
    let strip := (65536 / batch / 64) * 64
    batch * cols ≤ 65536 ∧ 64 ≤ strip ∧ strip % 64 = 0 ∧ strip * batch ≤ 65536 := by
  dsimp only
  have bound : 64 ≤ 65536 / batch :=
    (Nat.le_div_iff_mul_le positive).mpr (by omega)
  refine ⟨Nat.le_trans (Nat.mul_le_mul_right cols fits) (Nat.div_mul_le_self _ _),
    by omega, by omega, ?_⟩
  exact Nat.le_trans (Nat.mul_le_mul_right batch (Nat.div_mul_le_self _ _))
    (Nat.div_mul_le_self _ _)

/-- Routed expert batches use one strip for each projection. For inputs
    already aligned to 64 channels, the limits apply to H → 2E and E → H. -/
theorem rpc_expert_pair_windows (h e batch : Nat)
    (hh : 0 < h) (he : 0 < e) (bh : h ≤ 4096) (be : e ≤ 4096)
    (positive : 0 < batch) (width : batch ≤ 8) :
    let strip := (65536 / batch / 64) * 64
    batch ≤ 65536 / h ∧ 2 * e ≤ strip ∧ batch ≤ 65536 / e ∧ h ≤ strip := by
  dsimp only
  have room : 8192 ≤ 65536 / batch := (Nat.le_div_iff_mul_le positive).mpr (by omega)
  refine ⟨(Nat.le_div_iff_mul_le hh).mpr ?_, by omega,
          (Nat.le_div_iff_mul_le he).mpr ?_, by omega⟩
  · exact Nat.le_trans (Nat.mul_le_mul_right h width) (by omega)
  · exact Nat.le_trans (Nat.mul_le_mul_right e width) (by omega)

end LeanInfer.Proofs
