/-!
# 11-run `receipts.json` auto-tuning campaign

A campaign is exactly eleven runs with distinct `runId`s `0..10`. Each run records one
`(mtpWidth, chunkTokens, engramPrefetchDepth)` configuration and the counters a safety gate
reads. The winner is the safety-passing run with the highest `effectiveTokPerSec`; ties break
on lower `peakTempC`, then lower `runId`.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- Raw observations for reproducing rates and signed cache changes. The first
    emitted token belongs to prefill and is excluded from decodedTokens. -/
structure TuneMeasurements where
  promptTokens : Nat
  prefillMs : Nat
  decodedTokens : Nat
  decodeMs : Nat
  mtpSteps : Nat
  mtpAccepted : Nat
  cachedBeforeKiB : Nat
  cachedAfterKiB : Nat
  deriving Repr, DecidableEq, Inhabited

/-- One measured configuration of the auto-tuning campaign. -/
structure TuneRunReceipt where
  runId : Nat
  mtpWidth : Nat
  chunkTokens : Nat
  engramPrefetchDepth : Nat
  adspSsrCount : Nat
  lmkdKillCount : Nat
  pageCacheDeltaKb : Nat
  peakRssMiB : Nat
  peakTempC : Nat
  effectiveTokPerSec : Nat
  measurements : Option TuneMeasurements := none
  deriving Repr, DecidableEq, Inhabited

/-- Caps the safety gate compares against. -/
structure TuneGateLimits where
  maxRssMiB : Nat
  maxTempC : Nat
  deriving Repr, DecidableEq, Inhabited

/-- An 11-run campaign and the limits every run is judged against. -/
structure TuneCampaign where
  limits : TuneGateLimits
  runs : List TuneRunReceipt
  deriving Repr, DecidableEq, Inhabited

/-- `chunkTokens` is one of the three decode chunks the campaign is allowed to try. -/
def chunkTokensOk (n : Nat) : Prop :=
  n = 16 ∨ n = 32 ∨ n = 64

def chunkTokensOkBool (n : Nat) : Bool :=
  n == 16 || n == 32 || n == 64

theorem chunkTokensOk_iff_bool (n : Nat) : chunkTokensOk n ↔ chunkTokensOkBool n = true := by
  unfold chunkTokensOk chunkTokensOkBool
  simp only [Bool.or_eq_true, beq_iff_eq]
  exact or_assoc.symm

instance : DecidablePred chunkTokensOk := fun n =>
  decidable_of_iff (chunkTokensOkBool n = true) (chunkTokensOk_iff_bool n).symm

/-- Configuration bounds: MTP width `1..8`, chunk in `{16, 32, 64}`, prefetch depth `1..4`. -/
def TuneRunReceipt.configOk (r : TuneRunReceipt) : Prop :=
  1 ≤ r.mtpWidth ∧ r.mtpWidth ≤ 8 ∧
  chunkTokensOk r.chunkTokens ∧
  1 ≤ r.engramPrefetchDepth ∧ r.engramPrefetchDepth ≤ 4

def TuneRunReceipt.configOkBool (r : TuneRunReceipt) : Bool :=
  decide (1 ≤ r.mtpWidth) && decide (r.mtpWidth ≤ 8) &&
    chunkTokensOkBool r.chunkTokens &&
    decide (1 ≤ r.engramPrefetchDepth) && decide (r.engramPrefetchDepth ≤ 4)

theorem TuneRunReceipt.configOk_iff_bool (r : TuneRunReceipt) :
    r.configOk ↔ r.configOkBool = true := by
  unfold TuneRunReceipt.configOk TuneRunReceipt.configOkBool
  simp only [Bool.and_eq_true, decide_eq_true_eq, chunkTokensOk_iff_bool]
  constructor
  · intro h
    exact ⟨⟨⟨⟨h.1, h.2.1⟩, h.2.2.1⟩, h.2.2.2.1⟩, h.2.2.2.2⟩
  · intro h
    exact ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

instance : DecidablePred TuneRunReceipt.configOk := fun r =>
  decidable_of_iff (r.configOkBool = true) (TuneRunReceipt.configOk_iff_bool r).symm

/-- Safety gate: no SSR, no `lmkd` kill, no page-cache growth, RSS and temperature inside the
    limits, and a positive effective throughput. -/
def TuneRunReceipt.passesSafety (limits : TuneGateLimits) (r : TuneRunReceipt) : Prop :=
  r.adspSsrCount = 0 ∧ r.lmkdKillCount = 0 ∧ r.pageCacheDeltaKb = 0 ∧
  r.peakRssMiB ≤ limits.maxRssMiB ∧ r.peakTempC ≤ limits.maxTempC ∧
  0 < r.effectiveTokPerSec

def TuneRunReceipt.passesSafetyBool (limits : TuneGateLimits) (r : TuneRunReceipt) : Bool :=
  decide (r.adspSsrCount = 0) && decide (r.lmkdKillCount = 0) &&
    decide (r.pageCacheDeltaKb = 0) && decide (r.peakRssMiB ≤ limits.maxRssMiB) &&
    decide (r.peakTempC ≤ limits.maxTempC) && decide (0 < r.effectiveTokPerSec)

theorem TuneRunReceipt.passesSafety_iff_bool (limits : TuneGateLimits) (r : TuneRunReceipt) :
    r.passesSafety limits ↔ r.passesSafetyBool limits = true := by
  unfold TuneRunReceipt.passesSafety TuneRunReceipt.passesSafetyBool
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro h
    exact ⟨⟨⟨⟨⟨h.1, h.2.1⟩, h.2.2.1⟩, h.2.2.2.1⟩, h.2.2.2.2.1⟩, h.2.2.2.2.2⟩
  · intro h
    exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

instance instDecidablePassesSafety (limits : TuneGateLimits) : DecidablePred (TuneRunReceipt.passesSafety limits) :=
  fun r => decidable_of_iff (r.passesSafetyBool limits = true) (TuneRunReceipt.passesSafety_iff_bool limits r).symm

/-- `runs` is exactly `runId = i, i + 1, …` with no gaps. `runIdsExact rs 0` is ids `0..length-1`. -/
def runIdsExact : List TuneRunReceipt → Nat → Prop
  | [], _ => True
  | r :: rs, i => r.runId = i ∧ runIdsExact rs (i + 1)

def runIdsExactBool : List TuneRunReceipt → Nat → Bool
  | [], _ => true
  | r :: rs, i => decide (r.runId = i) && runIdsExactBool rs (i + 1)

theorem runIdsExact_iff_bool : ∀ (rs : List TuneRunReceipt) (i : Nat),
    runIdsExact rs i ↔ runIdsExactBool rs i = true
  | [], _ => by simp [runIdsExact, runIdsExactBool]
  | r :: rs, i => by
    simp only [runIdsExact, runIdsExactBool, Bool.and_eq_true, decide_eq_true_eq]
    exact and_congr_right fun _ => runIdsExact_iff_bool rs (i + 1)

/-- Eleven runs, ids `0..10` in order, every configuration inside the campaign bounds. -/
def TuneCampaign.valid (c : TuneCampaign) : Prop :=
  c.runs.length = 11 ∧ runIdsExact c.runs 0 ∧ ∀ r, r ∈ c.runs → r.configOk

def TuneCampaign.validBool (c : TuneCampaign) : Bool :=
  decide (c.runs.length = 11) && runIdsExactBool c.runs 0 &&
    c.runs.all (fun r => r.configOkBool)

theorem TuneCampaign.valid_iff_validBool (c : TuneCampaign) :
    c.valid ↔ c.validBool = true := by
  unfold TuneCampaign.valid TuneCampaign.validBool
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, runIdsExact_iff_bool,
    TuneRunReceipt.configOk_iff_bool]
  constructor
  · intro h
    exact ⟨⟨h.1, h.2.1⟩, h.2.2⟩
  · intro h
    exact ⟨h.1.1, h.1.2, h.2⟩

instance : DecidablePred TuneCampaign.valid := fun c =>
  decidable_of_iff (c.validBool = true) (TuneCampaign.valid_iff_validBool c).symm

/-- `a` ranks strictly above `b`: higher throughput, then cooler, then lower `runId`.
    An equal triple is not better, so the earlier run stays. -/
def tuneBetter (a b : TuneRunReceipt) : Prop :=
  b.effectiveTokPerSec < a.effectiveTokPerSec ∨
    (a.effectiveTokPerSec = b.effectiveTokPerSec ∧
      (a.peakTempC < b.peakTempC ∨ (a.peakTempC = b.peakTempC ∧ a.runId < b.runId)))

def tuneBetterBool (a b : TuneRunReceipt) : Bool :=
  decide (b.effectiveTokPerSec < a.effectiveTokPerSec) ||
    (decide (a.effectiveTokPerSec = b.effectiveTokPerSec) &&
      (decide (a.peakTempC < b.peakTempC) ||
        (decide (a.peakTempC = b.peakTempC) && decide (a.runId < b.runId))))

theorem tuneBetter_iff_bool (a b : TuneRunReceipt) :
    tuneBetter a b ↔ tuneBetterBool a b = true := by
  unfold tuneBetter tuneBetterBool
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]

/-- First maximum of `rs` under `tuneBetter`, starting from `best`. -/
def foldBetter (best : TuneRunReceipt) : List TuneRunReceipt → TuneRunReceipt
  | [] => best
  | r :: rs => foldBetter (if tuneBetterBool r best then r else best) rs

/-- Highest-throughput safety-passing run, or `none` when the campaign is invalid or no run
    passes the gate. Among equal throughputs the cooler run wins, then the lower `runId`.
    The score orders temperature and `runId` ascending, so a later equal run does not replace
    an earlier one. -/
def selectBestReceipt (c : TuneCampaign) : Option TuneRunReceipt :=
  if c.validBool then
    match c.runs.filter (fun r => r.passesSafetyBool c.limits) with
    | [] => none
    | r :: rs => some (foldBetter r rs)
  else
    none

def jsonNat (n : Nat) : String :=
  toString n

def TuneMeasurements.toJson (m : TuneMeasurements) : String :=
  "{" ++
  "\"promptTokens\":" ++ jsonNat m.promptTokens ++ "," ++
  "\"prefillMs\":" ++ jsonNat m.prefillMs ++ "," ++
  "\"decodedTokens\":" ++ jsonNat m.decodedTokens ++ "," ++
  "\"decodeMs\":" ++ jsonNat m.decodeMs ++ "," ++
  "\"mtpSteps\":" ++ jsonNat m.mtpSteps ++ "," ++
  "\"mtpAccepted\":" ++ jsonNat m.mtpAccepted ++ "," ++
  "\"cachedBeforeKiB\":" ++ jsonNat m.cachedBeforeKiB ++ "," ++
  "\"cachedAfterKiB\":" ++ jsonNat m.cachedAfterKiB ++
  "}"

def TuneRunReceipt.toJson (r : TuneRunReceipt) : String :=
  "{" ++
  "\"runId\":" ++ jsonNat r.runId ++ "," ++
  "\"mtpWidth\":" ++ jsonNat r.mtpWidth ++ "," ++
  "\"chunkTokens\":" ++ jsonNat r.chunkTokens ++ "," ++
  "\"engramPrefetchDepth\":" ++ jsonNat r.engramPrefetchDepth ++ "," ++
  "\"adspSsrCount\":" ++ jsonNat r.adspSsrCount ++ "," ++
  "\"lmkdKillCount\":" ++ jsonNat r.lmkdKillCount ++ "," ++
  "\"pageCacheDeltaKb\":" ++ jsonNat r.pageCacheDeltaKb ++ "," ++
  "\"peakRssMiB\":" ++ jsonNat r.peakRssMiB ++ "," ++
  "\"peakTempC\":" ++ jsonNat r.peakTempC ++ "," ++
  "\"effectiveTokPerSec\":" ++ jsonNat r.effectiveTokPerSec ++
  (match r.measurements with
   | some m => ",\"measurements\":" ++ m.toJson
   | none => "") ++
  "}"

def joinJson (xs : List String) : String :=
  match xs with
  | [] => ""
  | [x] => x
  | x :: xs => x ++ "," ++ joinJson xs

/-- Deterministic `receipts.json` document: limits, then runs in campaign order. -/
def TuneCampaign.toJson (c : TuneCampaign) : String :=
  "{" ++
  "\"maxRssMiB\":" ++ jsonNat c.limits.maxRssMiB ++ "," ++
  "\"maxTempC\":" ++ jsonNat c.limits.maxTempC ++ "," ++
  "\"runs\":[" ++ joinJson (c.runs.map TuneRunReceipt.toJson) ++
  "]}"

end LeanInfer.Contracts
