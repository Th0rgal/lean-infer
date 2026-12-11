import LeanInfer.Contracts.PrefixCache

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# 4 KB prefix-cache layout

A valid layout stores only 4096-aligned spans that fit in `capacityBytes`. Unaligned offsets,
unaligned lengths, overlapping spans and spans past the capacity are not valid.
-/

theorem prefix_valid_entry_aligned (l : PrefixCacheLayout) (hv : l.valid)
    (e : PrefixCacheEntry) (he : e ∈ l.entries) :
    e.offsetBytes % 4096 = 0 ∧ e.byteLen % 4096 = 0 ∧
      0 < e.byteLen ∧ e.offsetBytes + e.byteLen ≤ l.capacityBytes ∧
      0 < l.capacityBytes ∧ l.capacityBytes % 4096 = 0 := by
  obtain ⟨hpage, hcap, halign, _⟩ := hv
  obtain ⟨hoff, hlen, hfit⟩ := halign e he
  obtain ⟨hpos, hmod⟩ := hlen
  obtain ⟨hcapPos, hcapMod⟩ := hcap
  have hpage' : prefixPageBytes = 4096 := hpage
  exact ⟨hpage' ▸ hoff, hpage' ▸ hmod, hpos, hfit, hcapPos, hpage' ▸ hcapMod⟩

mutual
private theorem lookupAcc_none (query : List Nat) :
    ∀ es e, lookupPrefixAcc query none es = some e →
      e ∈ es ∧ isTokenPrefix e.tokens query ∧
        ∀ e', e' ∈ es → isTokenPrefix e'.tokens query → e'.tokens.length ≤ e.tokens.length
  | [], _, h => by simp [lookupPrefixAcc] at h
  | e0 :: es, e, h => by
    simp only [lookupPrefixAcc] at h
    by_cases hp : isTokenPrefixBool e0.tokens query = true
    · have hpre : isTokenPrefix e0.tokens query := (isTokenPrefix_iff_bool _ _).mpr hp
      simp only [hp, ite_true] at h
      have ih := lookupAcc_some query e0 hpre es e h
      refine ⟨?_, ih.2.1, ?_⟩
      · rcases ih.1 with heq | hmem
        · exact heq.symm ▸ List.mem_cons_self
        · exact List.mem_cons_of_mem _ hmem
      · intro e' he' hpre'
        cases List.mem_cons.mp he' with
        | inl heq =>
          subst heq
          exact ih.2.2.1
        | inr htail => exact ih.2.2.2 e' htail hpre'
    · simp only [hp] at h
      have ih := lookupAcc_none query es e h
      refine ⟨List.mem_cons_of_mem _ ih.1, ih.2.1, ?_⟩
      intro e' he' hpre'
      cases List.mem_cons.mp he' with
      | inl heq =>
        subst heq
        exact absurd ((isTokenPrefix_iff_bool _ _).mp hpre') (by simpa using hp)
      | inr htail => exact ih.2.2 e' htail hpre'

private theorem lookupAcc_some (query : List Nat) (b0 : PrefixCacheEntry)
    (hb0 : isTokenPrefix b0.tokens query) :
    ∀ es e, lookupPrefixAcc query (some b0) es = some e →
      (e = b0 ∨ e ∈ es) ∧ isTokenPrefix e.tokens query ∧
        b0.tokens.length ≤ e.tokens.length ∧
        ∀ e', e' ∈ es → isTokenPrefix e'.tokens query → e'.tokens.length ≤ e.tokens.length
  | [], e, h => by
    simp [lookupPrefixAcc] at h
    subst h
    exact ⟨Or.inl rfl, hb0, Nat.le_refl _, fun _ hempty _ => by cases hempty⟩
  | e0 :: es, e, h => by
    simp only [lookupPrefixAcc] at h
    by_cases hp : isTokenPrefixBool e0.tokens query = true
    · have hpre : isTokenPrefix e0.tokens query := (isTokenPrefix_iff_bool _ _).mpr hp
      simp only [hp, ite_true] at h
      by_cases hlen : b0.tokens.length < e0.tokens.length
      · simp only [hlen, ite_true] at h
        have ih := lookupAcc_some query e0 hpre es e h
        refine ⟨?_, ih.2.1, Nat.le_trans (Nat.le_of_lt hlen) ih.2.2.1, ?_⟩
        · rcases ih.1 with heq | hmem
          · exact Or.inr (heq.symm ▸ List.mem_cons_self)
          · exact Or.inr (List.mem_cons_of_mem _ hmem)
        · intro e' he' hpre'
          cases List.mem_cons.mp he' with
          | inl heq =>
            subst heq
            exact ih.2.2.1
          | inr htail => exact ih.2.2.2 e' htail hpre'
      · simp only [hlen, ite_false] at h
        have ih := lookupAcc_some query b0 hb0 es e h
        refine ⟨?_, ih.2.1, ih.2.2.1, ?_⟩
        · rcases ih.1 with heq | hmem
          · exact Or.inl heq
          · exact Or.inr (List.mem_cons_of_mem _ hmem)
        · intro e' he' hpre'
          cases List.mem_cons.mp he' with
          | inl heq =>
            subst heq
            have hle : e'.tokens.length ≤ b0.tokens.length := Nat.le_of_not_lt hlen
            exact Nat.le_trans hle ih.2.2.1
          | inr htail => exact ih.2.2.2 e' htail hpre'
    · simp only [hp] at h
      have ih := lookupAcc_some query b0 hb0 es e h
      refine ⟨?_, ih.2.1, ih.2.2.1, ?_⟩
      · rcases ih.1 with heq | hmem
        · exact Or.inl heq
        · exact Or.inr (List.mem_cons_of_mem _ hmem)
      · intro e' he' hpre'
        cases List.mem_cons.mp he' with
        | inl heq =>
          subst heq
          exact absurd ((isTokenPrefix_iff_bool _ _).mp hpre') (by simpa using hp)
        | inr htail => exact ih.2.2.2 e' htail hpre'
end

/-- A hit is a stored entry, it is a token prefix of the query, and no other matching entry is
    longer. An earlier entry of the same length is kept. -/
theorem lookupPrefix_sound (l : PrefixCacheLayout) (q : List Nat) (e : PrefixCacheEntry)
    (h : lookupPrefix l q = some e) :
    e ∈ l.entries ∧ isTokenPrefix e.tokens q ∧
      ∀ e', e' ∈ l.entries → isTokenPrefix e'.tokens q → e'.tokens.length ≤ e.tokens.length := by
  unfold lookupPrefix at h
  exact lookupAcc_none q l.entries e h

/-! ## Concrete trace and mutant refutations -/

def prefixEntry (off len : Nat) (tokens : List Nat) : PrefixCacheEntry :=
  { tokens := tokens, prefixHash := tokens.foldl (fun a t => a * 131 + t + 1) 0,
    offsetBytes := off, byteLen := len }

def prefixLayoutOk : PrefixCacheLayout :=
  { capacityBytes := 16384
    entries :=
      [ prefixEntry 0 4096 [1, 2]
      , prefixEntry 4096 8192 [1, 2, 3, 4]
      , prefixEntry 12288 4096 [9] ] }

theorem prefix_trace_valid : prefixLayoutOk.valid := by
  decide

theorem prefix_trace_longest :
    lookupPrefix prefixLayoutOk [1, 2, 3, 4, 5] =
      some (prefixEntry 4096 8192 [1, 2, 3, 4]) := by
  decide

/-- A query the longer entry does not cover still hits the shorter stored prefix. -/
theorem prefix_trace_shorter_fallback :
    lookupPrefix prefixLayoutOk [1, 2, 9] = some (prefixEntry 0 4096 [1, 2]) := by
  decide

theorem prefix_mutant_unaligned_offset :
    ¬({ capacityBytes := 8192,
        entries := [prefixEntry 4095 4096 [1]] } : PrefixCacheLayout).valid := by
  decide

theorem prefix_mutant_unaligned_length :
    ¬({ capacityBytes := 8192,
        entries := [prefixEntry 0 100 [1]] } : PrefixCacheLayout).valid := by
  decide

theorem prefix_mutant_overlap :
    ¬({ capacityBytes := 16384,
        entries := [prefixEntry 0 8192 [1], prefixEntry 4096 4096 [2]] } : PrefixCacheLayout).valid := by
  decide

theorem prefix_mutant_out_of_bounds :
    ¬({ capacityBytes := 8192,
        entries := [prefixEntry 4096 8192 [1]] } : PrefixCacheLayout).valid := by
  decide

end LeanInfer.Proofs
