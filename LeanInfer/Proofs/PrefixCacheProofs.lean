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
      0 < e.byteLen ∧ e.offsetBytes + e.byteLen ≤ l.capacityBytes := by
  obtain ⟨hpage, halign, _⟩ := hv
  obtain ⟨hoff, hlen, hfit⟩ := halign e he
  obtain ⟨hpos, hmod⟩ := hlen
  have hpage' : prefixPageBytes = 4096 := hpage
  exact ⟨hpage' ▸ hoff, hpage' ▸ hmod, hpos, hfit⟩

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
    lookupPrefix prefixLayoutOk (prefixEntry 4096 8192 [1, 2, 3, 4]).prefixHash [1, 2, 3, 4, 5] =
      some (prefixEntry 4096 8192 [1, 2, 3, 4]) := by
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
