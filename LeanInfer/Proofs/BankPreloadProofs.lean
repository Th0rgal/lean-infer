import LeanInfer.Contracts.BankPreload

namespace LeanInfer.Contracts

theorem charge_covers (used bytes n : Nat) :
    used * (n + 1) + bytes ≤ (used + (bytes + n) / (n + 1)) * (n + 1) := by
  rw [Nat.add_mul]
  apply Nat.add_le_add_left
  have hmod := Nat.mod_lt (bytes + n) (show 0 < n + 1 from Nat.succ_pos n)
  have heq := Nat.div_add_mod (bytes + n) (n + 1)
  rw [Nat.mul_comm] at heq
  omega

/-- A capped admission pays for the entire bank, respects the aggregate cap and
leaves at least 2560 MiB plus 8 MiB staging in the sampled headroom. -/
theorem preload_capped {used charge cap total : Nat} {available : Option Nat}
    (h : admitBank? used charge available (some cap) = some total) :
    total = used + charge ∧ total ≤ cap ∧
    ∃ free, available = some free ∧ total - used + 2568 ≤ free := by
  unfold admitBank? at h
  cases available with
  | none => simp at h
  | some free =>
    simp [Option.any] at h
    obtain ⟨hfree, hcap, rfl⟩ := h
    exact ⟨rfl, hcap, free, rfl, by simpa using hfree⟩

theorem preload_exact_fit :
    preloadTotal? 1399 (536 * 1048576) (some 3104) (some 1935) = some 1935 := by
  decide

/-- A per-bank cap would let this second bank overspend the cumulative budget. -/
theorem preload_rejects_individual_fit :
    536 ≤ (1934 : Nat) ∧
    preloadTotal? 1399 (536 * 1048576) (some 3104) (some 1934) = none := by
  decide

theorem expertBudget_bounded {used request amount : Nat} {available limit : Option Nat}
    (h : expertBudgetMiB used request available limit = amount) (hp : 0 < amount) :
    amount ≤ request ∧ amount * 1048576 < 2^64 ∧
    ∃ free cap, available = some free ∧ limit = some cap ∧
      used + amount ≤ cap ∧ amount + 2568 ≤ free := by
  cases available with
  | none => simp [expertBudgetMiB] at h; omega
  | some free =>
    cases limit with
    | none => simp [expertBudgetMiB] at h; omega
    | some cap =>
      simp only [expertBudgetMiB] at h
      exact ⟨by omega, by omega, free, cap, rfl, rfl, by omega, by omega⟩

theorem expertBudget_share (budget banks reserved : Nat)
    (h : reserved ≤ budget / banks) : banks * reserved ≤ budget :=
  Nat.le_trans (Nat.mul_le_mul_left banks h) (Nat.mul_div_le budget banks)

theorem expertBudget_nonvacuous :
    expertBudgetMiB 1935 4096 (some 5000) (some 4096) = 2161 ∧
    expertBudgetMiB 1935 4096 (some 3000) (some 4096) = 432 ∧
    expertBudgetMiB 1935 4096 none (some 4096) = 0 := by
  decide

end LeanInfer.Contracts
