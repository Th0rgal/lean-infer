/-!
# 4 KB UFS prefix-cache layout

Every stored KV / DeltaNet prefix occupies a flash-page-aligned span: `pageBytes = 4096`,
`capacityBytes`, `offsetBytes` and `byteLen` are multiples of 4096, `byteLen > 0`, and the span
fits in `capacityBytes`. Stored entries do not overlap. Lookup returns the longest stored token
prefix of the query (a shorter entry still matches a longer query), and the lowest index when two
entries share that length. `prefixHash` is stored metadata and is not consulted.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- One flash page. UFS `O_DIRECT` transfers are multiples of this. -/
def prefixPageBytes : Nat := 4096

/-- One stored prefix: the token ids it covers, their hash, and the aligned byte span. -/
structure PrefixCacheEntry where
  tokens : List Nat
  prefixHash : Nat
  offsetBytes : Nat
  byteLen : Nat
  deriving Repr, DecidableEq, Inhabited

/-- A prefix cache of `capacityBytes` holding `entries`. -/
structure PrefixCacheLayout where
  capacityBytes : Nat
  entries : List PrefixCacheEntry
  deriving Repr, DecidableEq, Inhabited

/-- `n` is a positive multiple of 4096. -/
def pageMultiple (n : Nat) : Prop :=
  0 < n ∧ n % prefixPageBytes = 0

def pageMultipleBool (n : Nat) : Bool :=
  decide (0 < n) && decide (n % prefixPageBytes = 0)

theorem pageMultiple_iff_bool (n : Nat) : pageMultiple n ↔ pageMultipleBool n = true := by
  unfold pageMultiple pageMultipleBool
  simp only [Bool.and_eq_true, decide_eq_true_eq]

/-- `offset` is 4096-aligned (zero is aligned) and `byteLen` is a positive page multiple that
    does not run past `capacity`. -/
def PrefixCacheEntry.aligned (capacity : Nat) (e : PrefixCacheEntry) : Prop :=
  e.offsetBytes % prefixPageBytes = 0 ∧
  pageMultiple e.byteLen ∧
  e.offsetBytes + e.byteLen ≤ capacity

def PrefixCacheEntry.alignedBool (capacity : Nat) (e : PrefixCacheEntry) : Bool :=
  decide (e.offsetBytes % prefixPageBytes = 0) &&
    pageMultipleBool e.byteLen &&
    decide (e.offsetBytes + e.byteLen ≤ capacity)

theorem PrefixCacheEntry.aligned_iff_bool (capacity : Nat) (e : PrefixCacheEntry) :
    e.aligned capacity ↔ e.alignedBool capacity = true := by
  unfold PrefixCacheEntry.aligned PrefixCacheEntry.alignedBool
  simp only [Bool.and_eq_true, decide_eq_true_eq, pageMultiple_iff_bool]
  constructor
  · intro h
    exact ⟨⟨h.1, h.2.1⟩, h.2.2⟩
  · intro h
    exact ⟨h.1.1, h.1.2, h.2⟩

/-- Half-open spans `[a, a + aLen)` and `[b, b + bLen)` share no byte. -/
def spansDisjoint (a aLen b bLen : Nat) : Prop :=
  a + aLen ≤ b ∨ b + bLen ≤ a

def spansDisjointBool (a aLen b bLen : Nat) : Bool :=
  decide (a + aLen ≤ b) || decide (b + bLen ≤ a)

theorem spansDisjoint_iff_bool (a aLen b bLen : Nat) :
    spansDisjoint a aLen b bLen ↔ spansDisjointBool a aLen b bLen = true := by
  unfold spansDisjoint spansDisjointBool
  simp only [Bool.or_eq_true, decide_eq_true_eq]

/-- Every pair of distinct entries has disjoint spans. -/
def entriesDisjoint : List PrefixCacheEntry → Prop
  | [] => True
  | e :: es =>
    (∀ e', e' ∈ es → spansDisjoint e.offsetBytes e.byteLen e'.offsetBytes e'.byteLen) ∧
      entriesDisjoint es

def entriesDisjointBool : List PrefixCacheEntry → Bool
  | [] => true
  | e :: es =>
    es.all (fun e' => spansDisjointBool e.offsetBytes e.byteLen e'.offsetBytes e'.byteLen) &&
      entriesDisjointBool es

theorem entriesDisjoint_iff_bool : ∀ es : List PrefixCacheEntry,
    entriesDisjoint es ↔ entriesDisjointBool es = true
  | [] => by simp [entriesDisjoint, entriesDisjointBool]
  | e :: es => by
    simp only [entriesDisjoint, entriesDisjointBool, Bool.and_eq_true, List.all_eq_true,
      spansDisjoint_iff_bool]
    exact and_congr_right fun _ => entriesDisjoint_iff_bool es

/-- Page size is 4096, the file itself is a positive page multiple, every entry is aligned and in
    range, and no two entries overlap. -/
def PrefixCacheLayout.valid (l : PrefixCacheLayout) : Prop :=
  prefixPageBytes = 4096 ∧
  pageMultiple l.capacityBytes ∧
  (∀ e, e ∈ l.entries → e.aligned l.capacityBytes) ∧
  entriesDisjoint l.entries

def PrefixCacheLayout.validBool (l : PrefixCacheLayout) : Bool :=
  decide (prefixPageBytes = 4096) &&
    pageMultipleBool l.capacityBytes &&
    l.entries.all (fun e => e.alignedBool l.capacityBytes) &&
    entriesDisjointBool l.entries

theorem PrefixCacheLayout.valid_iff_validBool (l : PrefixCacheLayout) :
    l.valid ↔ l.validBool = true := by
  unfold PrefixCacheLayout.valid PrefixCacheLayout.validBool
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    pageMultiple_iff_bool, PrefixCacheEntry.aligned_iff_bool, entriesDisjoint_iff_bool]
  constructor
  · intro h
    exact ⟨⟨⟨h.1, h.2.1⟩, h.2.2.1⟩, h.2.2.2⟩
  · intro h
    exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

instance : DecidablePred PrefixCacheLayout.valid := fun l =>
  decidable_of_iff (l.validBool = true) (PrefixCacheLayout.valid_iff_validBool l).symm

/-- `pre` is a (not necessarily proper) prefix of `full`. -/
def isTokenPrefix (pre full : List Nat) : Prop :=
  pre.isPrefixOf full = true

def isTokenPrefixBool (pre full : List Nat) : Bool :=
  pre.isPrefixOf full

theorem isTokenPrefix_iff_bool (pre full : List Nat) :
    isTokenPrefix pre full ↔ isTokenPrefixBool pre full = true := by
  unfold isTokenPrefix isTokenPrefixBool
  exact Iff.rfl

/-- Best match so far: longest token prefix. An earlier entry of the same length stays, so a tie
    keeps the lowest index. `prefixHash` is stored metadata and is not part of the match. -/
def lookupPrefixAcc (query : List Nat) (best : Option PrefixCacheEntry) :
    List PrefixCacheEntry → Option PrefixCacheEntry
  | [] => best
  | e :: es =>
    let best' :=
      if isTokenPrefixBool e.tokens query then
        match best with
        | none => some e
        | some b =>
          if b.tokens.length < e.tokens.length then some e else some b
      else best
    lookupPrefixAcc query best' es

/-- Longest stored token prefix of `query`, or `none`. A shorter stored prefix still matches a
    longer query (`[1, 2]` matches `[1, 2, 9]`). Equal lengths keep the earlier entry. -/
def lookupPrefix (l : PrefixCacheLayout) (query : List Nat) : Option PrefixCacheEntry :=
  lookupPrefixAcc query none l.entries

end LeanInfer.Contracts
