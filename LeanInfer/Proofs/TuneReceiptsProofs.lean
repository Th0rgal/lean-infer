import LeanInfer.Contracts.TuneReceipts

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# 11-run auto-tuning receipts

`selectBestReceipt` returns a safety-passing member of a valid campaign, and no other
safety-passing run has a higher `effectiveTokPerSec`. It returns `none` exactly when the
campaign is invalid or no run passes the gate.
-/

/-- Raw diagnostics cannot change the safety verdict or the comparison of two runs. -/
theorem tuneMeasurements_independent (limits : TuneGateLimits) (a b : TuneRunReceipt)
    (ma mb : Option TuneMeasurements) :
    ({ a with measurements := ma }.passesSafety limits ↔ a.passesSafety limits) ∧
    (tuneBetter { a with measurements := ma } { b with measurements := mb } ↔ tuneBetter a b) :=
  ⟨Iff.rfl, Iff.rfl⟩

theorem foldBetter_mem (best : TuneRunReceipt) :
    ∀ rs r, foldBetter best rs = r → r = best ∨ r ∈ rs
  | [], r, h => by
    simp [foldBetter] at h
    exact Or.inl h.symm
  | r0 :: rs, r, h => by
    simp only [foldBetter] at h
    rcases foldBetter_mem (if tuneBetterBool r0 best then r0 else best) rs r h with hbest | hmem
    · by_cases hb : tuneBetterBool r0 best = true
      · simp only [hb, ite_true] at hbest
        subst hbest
        exact Or.inr List.mem_cons_self
      · simp only [hb] at hbest
        exact Or.inl hbest
    · exact Or.inr (List.mem_cons_of_mem _ hmem)

theorem foldBetter_safe (limits : TuneGateLimits) (best : TuneRunReceipt)
    (hbest : best.passesSafety limits) :
    ∀ rs, (∀ r, r ∈ rs → r.passesSafety limits) →
      (foldBetter best rs).passesSafety limits
  | [], _ => by simpa [foldBetter] using hbest
  | r0 :: rs, hrs => by
    simp only [foldBetter]
    by_cases hb : tuneBetterBool r0 best = true
    · simp only [hb, ite_true]
      exact foldBetter_safe limits r0 (hrs r0 List.mem_cons_self) rs
        fun r hr => hrs r (List.mem_cons_of_mem _ hr)
    · simp only [hb]
      exact foldBetter_safe limits best hbest rs fun r hr => hrs r (List.mem_cons_of_mem _ hr)

private theorem better_tok (a b : TuneRunReceipt) (h : tuneBetter a b) :
    b.effectiveTokPerSec ≤ a.effectiveTokPerSec := by
  unfold tuneBetter at h
  rcases h with hlt | ⟨_, _⟩
  · omega
  · omega

theorem not_better_tok_le (a b : TuneRunReceipt) (h : tuneBetterBool a b = false) :
    a.effectiveTokPerSec ≤ b.effectiveTokPerSec := by
  unfold tuneBetterBool at h
  simp only [Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not] at h
  omega

theorem not_tuneBetter_of_bool_false (a b : TuneRunReceipt) (h : tuneBetterBool a b = false) :
    ¬ tuneBetter a b := by
  intro hb
  have := (tuneBetter_iff_bool a b).mp hb
  simp [h] at this

private theorem foldBetter_beats (best : TuneRunReceipt) :
    ∀ rs, ¬ tuneBetter best (foldBetter best rs) ∧
      ∀ r, r ∈ rs → ¬ tuneBetter r (foldBetter best rs)
  | [] => by
    simp only [foldBetter]
    exact And.intro
      (by
        intro h
        unfold tuneBetter at h
        omega)
      (by
        intro _ hr
        cases hr)
  | r0 :: rs => by
    cases hb : tuneBetterBool r0 best with
    | false =>
      have hnot : ¬ tuneBetter r0 best := not_tuneBetter_of_bool_false r0 best hb
      have ih := foldBetter_beats best rs
      have hfold : foldBetter best (r0 :: rs) = foldBetter best rs := by
        simp [foldBetter, hb]
      refine ⟨by rw [hfold]; exact ih.1, ?_⟩
      intro r hr
      rw [hfold]
      cases List.mem_cons.mp hr with
      | inl heq =>
        subst heq
        intro hbet
        have hwin := ih.1
        unfold tuneBetter at hbet hwin hnot
        omega
      | inr hmem =>
        exact ih.2 r hmem
    | true =>
      have hbet0 : tuneBetter r0 best := (tuneBetter_iff_bool r0 best).mpr hb
      have ih := foldBetter_beats r0 rs
      have hfold : foldBetter best (r0 :: rs) = foldBetter r0 rs := by
        simp [foldBetter, hb]
      refine ⟨?_, ?_⟩
      · rw [hfold]
        intro hback
        have hwin := ih.1
        unfold tuneBetter at hback hwin hbet0
        omega
      · intro r hr
        rw [hfold]
        cases List.mem_cons.mp hr with
        | inl heq =>
          subst heq
          exact ih.1
        | inr hmem =>
          exact ih.2 r hmem

theorem foldBetter_ge (best : TuneRunReceipt) :
    ∀ rs r, r = best ∨ r ∈ rs → r.effectiveTokPerSec ≤ (foldBetter best rs).effectiveTokPerSec
  | [], r, hr => by
    simp only [foldBetter]
    rcases hr with heq | hr
    · subst heq
      exact Nat.le_refl _
    · cases hr
  | r0 :: rs, r, hr => by
    cases hb : tuneBetterBool r0 best with
    | true =>
      have hfold : foldBetter best (r0 :: rs) = foldBetter r0 rs := by
        simp [foldBetter, hb]
      rw [hfold]
      rcases hr with heq | hmem
      · have htok := better_tok r0 best ((tuneBetter_iff_bool r0 best).mpr (heq ▸ hb))
        have ih := foldBetter_ge r0 rs r0 (Or.inl rfl)
        exact heq ▸ (by omega)
      · cases List.mem_cons.mp hmem with
        | inl heq =>
          rw [heq]
          exact foldBetter_ge r0 rs r0 (Or.inl rfl)
        | inr htail =>
          exact foldBetter_ge r0 rs r (Or.inr htail)
    | false =>
      have hfold : foldBetter best (r0 :: rs) = foldBetter best rs := by
        simp [foldBetter, hb]
      rw [hfold]
      rcases hr with heq | hmem
      · rw [heq]
        exact foldBetter_ge best rs best (Or.inl rfl)
      · cases List.mem_cons.mp hmem with
        | inl heq2 =>
          rw [heq2]
          have hle := not_better_tok_le r0 best hb
          have ih := foldBetter_ge best rs best (Or.inl rfl)
          omega
        | inr htail =>
          exact foldBetter_ge best rs r (Or.inr htail)

/-- The selected receipt is a safe member, and no other safe run is `tuneBetter` than it
    (throughput, then temperature, then `runId`). -/
theorem selectBestReceipt_sound (c : TuneCampaign) (r : TuneRunReceipt)
    (h : selectBestReceipt c = some r) :
    r ∈ c.runs ∧ r.passesSafety c.limits ∧
      ∀ r', r' ∈ c.runs → r'.passesSafety c.limits → ¬ tuneBetter r' r := by
  unfold selectBestReceipt at h
  by_cases hv : c.validBool = true
  · simp only [hv, ite_true] at h
    cases hsafe : c.runs.filter (fun x => x.passesSafetyBool c.limits) with
    | nil => simp [hsafe] at h
    | cons r0 rs =>
      simp only [hsafe, Option.some.injEq] at h
      subst h
      have hsub : ∀ x, x ∈ r0 :: rs → x ∈ c.runs ∧ x.passesSafety c.limits := by
        intro x hx
        have hfilter : x ∈ c.runs.filter (fun y => y.passesSafetyBool c.limits) := by
          simpa [hsafe] using hx
        have hmem := List.mem_filter.mp hfilter
        exact ⟨hmem.1, (TuneRunReceipt.passesSafety_iff_bool c.limits x).mpr hmem.2⟩
      have hfold := foldBetter_mem r0 rs (foldBetter r0 rs) rfl
      have hmemFold : foldBetter r0 rs ∈ r0 :: rs := by
        rcases hfold with h | h
        · rw [h]
          exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ h
      refine ⟨(hsub _ hmemFold).1,
        foldBetter_safe c.limits r0 ((hsub r0 List.mem_cons_self).2) rs
          (fun x hx => (hsub x (List.mem_cons_of_mem _ hx)).2), ?_⟩
      intro r' hr' hs' hbet
      have hpass : r'.passesSafetyBool c.limits = true :=
        (TuneRunReceipt.passesSafety_iff_bool c.limits r').mp hs'
      have hin : r' ∈ r0 :: rs := by
        have : r' ∈ c.runs.filter (fun y => y.passesSafetyBool c.limits) :=
          List.mem_filter.mpr ⟨hr', hpass⟩
        simpa [hsafe] using this
      have hbeats := foldBetter_beats r0 rs
      cases List.mem_cons.mp hin with
      | inl heq =>
        subst heq
        exact hbeats.1 hbet
      | inr hmem =>
        exact hbeats.2 r' hmem hbet
  · simp [hv] at h

theorem selectBestReceipt_none_iff (c : TuneCampaign) :
    selectBestReceipt c = none ↔ ¬ c.valid ∨ ∀ r, r ∈ c.runs → ¬ r.passesSafety c.limits := by
  unfold selectBestReceipt
  constructor
  · intro h
    by_cases hv : c.validBool = true
    · simp only [hv, ite_true] at h
      right
      intro r hr hp
      have hpass : r.passesSafetyBool c.limits = true :=
        (TuneRunReceipt.passesSafety_iff_bool c.limits r).mp hp
      have hin : r ∈ c.runs.filter (fun x => x.passesSafetyBool c.limits) :=
        List.mem_filter.mpr ⟨hr, hpass⟩
      cases hf : c.runs.filter (fun x => x.passesSafetyBool c.limits) with
      | nil => simp [hf] at hin
      | cons r0 rs => simp [hf] at h
    · left
      intro hv'
      exact hv ((TuneCampaign.valid_iff_validBool c).mp hv')
  · intro h
    rcases h with hnv | hnone
    · have hv : c.validBool = false := by
        cases hbool : c.validBool with
        | false => rfl
        | true => exact absurd ((TuneCampaign.valid_iff_validBool c).mpr hbool) hnv
      simp [hv]
    · by_cases hv : c.validBool = true
      · simp only [hv, ite_true]
        have hempty : c.runs.filter (fun r => r.passesSafetyBool c.limits) = [] := by
          apply List.filter_eq_nil_iff.mpr
          intro r hr hpass
          exact hnone r hr ((TuneRunReceipt.passesSafety_iff_bool c.limits r).mpr hpass)
        simp [hempty]
      · simp [hv]

/-! ## Concrete trace and mutant refutations -/

def tuneLimits : TuneGateLimits := { maxRssMiB := 2048, maxTempC := 85 }

def tuneRun (id width chunk depth tps temp : Nat) : TuneRunReceipt :=
  { runId := id, mtpWidth := width, chunkTokens := chunk, engramPrefetchDepth := depth,
    adspSsrCount := 0, lmkdKillCount := 0, pageCacheDeltaKb := 0,
    peakRssMiB := 1024, peakTempC := temp, effectiveTokPerSec := tps }

/-- Eleven safe runs. Run 7 is the unique throughput winner. -/
def tuneCampaign11 : TuneCampaign :=
  { limits := tuneLimits
    runs :=
      [ tuneRun 0 1 16 1 20 40
      , tuneRun 1 2 16 1 28 41
      , tuneRun 2 2 32 2 31 42
      , tuneRun 3 4 32 2 36 44
      , tuneRun 4 4 64 2 39 46
      , tuneRun 5 8 32 3 41 50
      , tuneRun 6 8 64 3 44 55
      , tuneRun 7 8 64 4 48 52
      , tuneRun 8 1 64 1 22 38
      , tuneRun 9 4 16 4 33 43
      , tuneRun 10 2 64 2 35 45 ] }

theorem tune_trace_selects_highest :
    selectBestReceipt tuneCampaign11 = some (tuneRun 7 8 64 4 48 52) := by
  decide

theorem tune_mutant_ten_runs :
    ¬({ limits := tuneLimits, runs := tuneCampaign11.runs.dropLast } : TuneCampaign).valid := by
  decide

def tuneUnsafeSsr : TuneCampaign :=
  { tuneCampaign11 with
    runs := tuneCampaign11.runs.set 3 { (tuneCampaign11.runs.get ⟨3, by decide⟩) with adspSsrCount := 1 } }

theorem tune_mutant_ssr_not_selected :
    ∀ r, selectBestReceipt tuneUnsafeSsr = some r → r.runId ≠ 3 := by
  decide

def tuneUnsafeLmkd : TuneCampaign :=
  { tuneCampaign11 with
    runs := tuneCampaign11.runs.set 7 { (tuneCampaign11.runs.get ⟨7, by decide⟩) with lmkdKillCount := 1 } }

theorem tune_mutant_lmkd_not_winner :
    selectBestReceipt tuneUnsafeLmkd ≠ some (tuneRun 7 8 64 4 48 52) := by
  decide

def tuneUnsafeCache : TuneCampaign :=
  { tuneCampaign11 with
    runs := tuneCampaign11.runs.set 7
      { (tuneCampaign11.runs.get ⟨7, by decide⟩) with pageCacheDeltaKb := 4 } }

theorem tune_mutant_page_cache_not_winner :
    selectBestReceipt tuneUnsafeCache ≠ some (tuneRun 7 8 64 4 48 52) := by
  decide

end LeanInfer.Proofs
