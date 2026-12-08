import LeanInfer.Spec

namespace LeanInfer.Proofs

open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec

private theorem add_mod_zero {a b m : Nat} (ha : a % m = 0) (hb : b % m = 0) :
    (a + b) % m = 0 := by
  rw [Nat.add_mod, ha, hb]
  simp

theorem alignUp_ge (x align : Nat) : x ≤ alignUp x align := by
  unfold alignUp
  by_cases h0 : align = 0
  · subst h0
    simp
  · have hpos : 0 < align := Nat.pos_of_ne_zero h0
    have hbeq : (align == 0) = false := beq_false_of_ne h0
    rw [hbeq]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hdiv := Nat.div_add_mod (x + align - 1) align
    have hmod := Nat.mod_lt (x + align - 1) hpos
    have hcomm : (x + align - 1) / align * align = align * ((x + align - 1) / align) :=
      Nat.mul_comm _ _
    omega

theorem alignUp_pos (x align : Nat) (hx : 0 < x) : 0 < alignUp x align := by
  have hge := alignUp_ge x align
  omega

theorem alignUp_mod (x align : Nat) (ha : 0 < align) : alignUp x align % align = 0 := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  have hbeq : (align == 0) = false := beq_false_of_ne hne
  rw [hbeq]
  simp only [Bool.false_eq_true, ↓reduceIte]
  exact Nat.mul_mod_left _ _

private theorem slicesSeparatedBy_symm {a b : SramSlice} {guardBytes : Nat}
    (h : SlicesSeparatedBy a b guardBytes) : SlicesSeparatedBy b a guardBytes := by
  cases h with
  | inl h1 => exact Or.inr h1
  | inr h2 => exact Or.inl h2

private theorem buildPingPongSteps_go_length (pingA pongB : SramSlice) :
    ∀ (idx rem : Nat), (buildPingPongSteps.go pingA pongB idx rem).length = rem
  | _, 0 => rfl
  | idx, rem + 1 => by
    simp [buildPingPongSteps.go, buildPingPongSteps_go_length pingA pongB (idx + 1) rem]

private theorem buildPingPongSteps_go_stepIdx (pingA pongB : SramSlice) :
    ∀ (idx rem : Nat),
      (buildPingPongSteps.go pingA pongB idx rem).map (·.stepIdx) = List.range' idx rem
  | _, 0 => rfl
  | idx, rem + 1 => by
    simp [buildPingPongSteps.go, List.range', buildPingPongSteps_go_stepIdx pingA pongB (idx + 1) rem]

private theorem buildPingPongSteps_go_mem (pingA pongB : SramSlice) (total : Nat) :
    ∀ (idx rem : Nat), idx + rem = total →
      ∀ step ∈ buildPingPongSteps.go pingA pongB idx rem,
        step.stepIdx < total ∧
        step.activeExpertSlot = step.stepIdx ∧
        step.waitDmaChannel = step.stepIdx % 2 ∧
        step.computeReadSlice = (if step.stepIdx % 2 == 0 then pingA else pongB) ∧
        step.dmaWriteSlice = (if step.stepIdx % 2 == 0 then pongB else pingA) ∧
        step.prefetchSlot? = (if step.stepIdx + 1 < total then some (step.stepIdx + 1) else none) ∧
        step.prefetchChannel? = (if step.stepIdx + 1 < total then some ((step.stepIdx + 1) % 2) else none)
  | _, 0, _, _, hmem => by
    simp [buildPingPongSteps.go] at hmem
  | idx, rem + 1, htot, step, hmem => by
    simp only [buildPingPongSteps.go, List.mem_cons] at hmem
    cases hmem with
    | inl heq =>
      subst heq
      dsimp only
      refine ⟨by omega, rfl, rfl, rfl, rfl, ?_, ?_⟩
      · by_cases hrem : rem > 0
        · have hlt : idx + 1 < total := by omega
          simp [hrem, hlt]
        · have hge : ¬(idx + 1 < total) := by omega
          simp [hrem, hge]
      · by_cases hrem : rem > 0
        · have hlt : idx + 1 < total := by omega
          simp [hrem, hlt]
        · have hge : ¬(idx + 1 < total) := by omega
          simp [hrem, hge]
    | inr htail =>
      exact buildPingPongSteps_go_mem pingA pongB total (idx + 1) rem (by omega) step htail

theorem planSramArena_sound
    (target : TargetProfile)
    (actBytes dmaSlotBytes stateBytes scratchBytes numActiveExperts : Nat)
    (plan : SramArenaPlan)
    (h : planSramArena target actBytes dmaSlotBytes stateBytes scratchBytes numActiveExperts = some plan) :
    SramArenaSound target plan := by
  unfold planSramArena at h
  dsimp only at h
  split at h
  · cases h
  · rename_i hguard
    simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hguard
    rcases hguard with ⟨⟨⟨⟨⟨hAlignNe, hExpNe⟩, hActNe⟩, hDmaNe⟩, hStateNe⟩, hScratchNe⟩
    have hAlignPos : 0 < target.tileAlignBytes := Nat.pos_of_ne_zero hAlignNe
    have hExpPos : 0 < numActiveExperts := Nat.pos_of_ne_zero hExpNe
    have hActPos : 0 < actBytes := Nat.pos_of_ne_zero hActNe
    have hDmaPos : 0 < dmaSlotBytes := Nat.pos_of_ne_zero hDmaNe
    have hStatePos : 0 < stateBytes := Nat.pos_of_ne_zero hStateNe
    have hScratchPos : 0 < scratchBytes := Nat.pos_of_ne_zero hScratchNe
    split at h
    · rename_i hfits
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hfits
      rcases hfits with ⟨hFitsSram, hFitsI32⟩
      injection h with hplan
      subst hplan
      let align := target.tileAlignBytes
      let guard := alignUp (Nat.max target.sramGuardBytes align) align
      let actLen := alignUp actBytes align
      let dmaLen := alignUp dmaSlotBytes align
      let stateLen := alignUp stateBytes align
      let scratchLen := alignUp scratchBytes align
      let off0 := 0
      let off1 := off0 + actLen + guard
      let off2 := off1 + dmaLen + guard
      let off3 := off2 + dmaLen + guard
      let off4 := off3 + stateLen + guard
      let total := off4 + scratchLen
      let sAct : SramSlice := { offset := off0, byteLen := actLen }
      let sPingA : SramSlice := { offset := off1, byteLen := dmaLen }
      let sPongB : SramSlice := { offset := off2, byteLen := dmaLen }
      let sState : SramSlice := { offset := off3, byteLen := stateLen }
      let sScratch : SramSlice := { offset := off4, byteLen := scratchLen }
      have hGuardMod : guard % align = 0 := alignUp_mod _ _ hAlignPos
      have hActMod : actLen % align = 0 := alignUp_mod _ _ hAlignPos
      have hDmaMod : dmaLen % align = 0 := alignUp_mod _ _ hAlignPos
      have hStateMod : stateLen % align = 0 := alignUp_mod _ _ hAlignPos
      have hScratchMod : scratchLen % align = 0 := alignUp_mod _ _ hAlignPos
      have hOff0Mod : off0 % align = 0 := Nat.zero_mod align
      have hOff1Mod : off1 % align = 0 := add_mod_zero (add_mod_zero hOff0Mod hActMod) hGuardMod
      have hOff2Mod : off2 % align = 0 := add_mod_zero (add_mod_zero hOff1Mod hDmaMod) hGuardMod
      have hOff3Mod : off3 % align = 0 := add_mod_zero (add_mod_zero hOff2Mod hDmaMod) hGuardMod
      have hOff4Mod : off4 % align = 0 := add_mod_zero (add_mod_zero hOff3Mod hStateMod) hGuardMod
      have hSepActPingA : SlicesSeparatedBy sAct sPingA guard :=
        Or.inl (by dsimp [sAct, sPingA, SramSlice.endOffset]; omega)
      have hSepActPongB : SlicesSeparatedBy sAct sPongB guard :=
        Or.inl (by dsimp [sAct, sPongB, SramSlice.endOffset]; omega)
      have hSepActState : SlicesSeparatedBy sAct sState guard :=
        Or.inl (by dsimp [sAct, sState, SramSlice.endOffset]; omega)
      have hSepActScratch : SlicesSeparatedBy sAct sScratch guard :=
        Or.inl (by dsimp [sAct, sScratch, SramSlice.endOffset]; omega)
      have hSepPingAPongB : SlicesSeparatedBy sPingA sPongB guard :=
        Or.inl (by dsimp [sPingA, sPongB, SramSlice.endOffset]; omega)
      have hSepPingAState : SlicesSeparatedBy sPingA sState guard :=
        Or.inl (by dsimp [sPingA, sState, SramSlice.endOffset]; omega)
      have hSepPingAScratch : SlicesSeparatedBy sPingA sScratch guard :=
        Or.inl (by dsimp [sPingA, sScratch, SramSlice.endOffset]; omega)
      have hSepPongBState : SlicesSeparatedBy sPongB sState guard :=
        Or.inl (by dsimp [sPongB, sState, SramSlice.endOffset]; omega)
      have hSepPongBScratch : SlicesSeparatedBy sPongB sScratch guard :=
        Or.inl (by dsimp [sPongB, sScratch, SramSlice.endOffset]; omega)
      have hSepStateScratch : SlicesSeparatedBy sState sScratch guard :=
        Or.inl (by dsimp [sState, sScratch, SramSlice.endOffset]; omega)
      have hRange : (buildPingPongSteps sPingA sPongB numActiveExperts).map (·.stepIdx) =
          List.range numActiveExperts := by
        rw [List.range_eq_range']
        exact buildPingPongSteps_go_stepIdx sPingA sPongB 0 numActiveExperts
      refine ⟨hFitsSram, hFitsI32, hExpPos,
        Nat.le_trans (Nat.le_max_right _ _) (alignUp_ge _ _),
        Nat.le_trans (Nat.le_max_left _ _) (alignUp_ge _ _),
        rfl, rfl,
        buildPingPongSteps_go_length sPingA sPongB 0 numActiveExperts,
        hRange,
        ⟨hAlignPos, alignUp_pos _ _ hActPos, hOff0Mod, hActMod,
          by dsimp [sAct, SramSlice.endOffset]; omega⟩,
        ⟨hAlignPos, alignUp_pos _ _ hDmaPos, hOff1Mod, hDmaMod,
          by dsimp [sPingA, SramSlice.endOffset]; omega⟩,
        ⟨hAlignPos, alignUp_pos _ _ hDmaPos, hOff2Mod, hDmaMod,
          by dsimp [sPongB, SramSlice.endOffset]; omega⟩,
        ⟨hAlignPos, alignUp_pos _ _ hStatePos, hOff3Mod, hStateMod,
          by dsimp [sState, SramSlice.endOffset]; omega⟩,
        ⟨hAlignPos, alignUp_pos _ _ hScratchPos, hOff4Mod, hScratchMod,
          by dsimp [sScratch, SramSlice.endOffset]; omega⟩,
        hSepActPingA, hSepActPongB, hSepActState, hSepActScratch,
        hSepPingAPongB, hSepPingAState, hSepPingAScratch,
        hSepPongBState, hSepPongBScratch, hSepStateScratch, ?_⟩
      intro step hmem
      have hstep := buildPingPongSteps_go_mem sPingA sPongB numActiveExperts 0 numActiveExperts
        (Nat.zero_add numActiveExperts) step hmem
      rcases hstep with ⟨hIdxLt, hSlotEq, hWaitEq, hComputeEq, hDmaEq, hPrefetchEq, hPrefetchChEq⟩
      refine ⟨hIdxLt, hSlotEq, hWaitEq, hComputeEq, hDmaEq, hPrefetchEq, hPrefetchChEq, ?_, ?_, ?_, ?_⟩
      · rw [hDmaEq, hComputeEq]
        by_cases hev : (step.stepIdx % 2 == 0) = true
        · simp only [hev, ↓reduceIte]
          exact slicesSeparatedBy_symm hSepPingAPongB
        · simp only [hev, Bool.false_eq_true, ↓reduceIte]
          exact hSepPingAPongB
      · rw [hDmaEq]
        by_cases hev : (step.stepIdx % 2 == 0) = true
        · simp only [hev, ↓reduceIte]
          exact slicesSeparatedBy_symm hSepActPongB
        · simp only [hev, Bool.false_eq_true, ↓reduceIte]
          exact slicesSeparatedBy_symm hSepActPingA
      · rw [hDmaEq]
        by_cases hev : (step.stepIdx % 2 == 0) = true
        · simp only [hev, ↓reduceIte]
          exact hSepPongBState
        · simp only [hev, Bool.false_eq_true, ↓reduceIte]
          exact hSepPingAState
      · rw [hDmaEq]
        by_cases hev : (step.stepIdx % 2 == 0) = true
        · simp only [hev, ↓reduceIte]
          exact hSepPongBScratch
        · simp only [hev, Bool.false_eq_true, ↓reduceIte]
          exact hSepPingAScratch
    · cases h

theorem qwen4HexagonVtcm_sound :
    ∃ plan,
      planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79 = some plan ∧
      SramArenaSound TargetProfile.sm8750HexagonV79 plan ∧
      plan.totalBytes = 8388608 := by
  cases h : planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79 with
  | none =>
    simp [planQwen4HexagonVtcm, planSramArena, alignUp, TargetProfile.sm8750HexagonV79] at h
  | some plan =>
    refine ⟨plan, rfl, ?_, ?_⟩
    · exact planSramArena_sound TargetProfile.sm8750HexagonV79
        1048576 1835008 1114112 2555392 9 plan h
    · simp only [planQwen4HexagonVtcm, planSramArena, alignUp, TargetProfile.sm8750HexagonV79] at h
      cases h
      rfl

end LeanInfer.Proofs
