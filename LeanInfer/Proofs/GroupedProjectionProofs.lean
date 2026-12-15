import Init

namespace LeanInfer.Proofs

/-- An expert offset plus its packed matrix fits the validated pitched bank.
    Covers the final matrix even when the last pitch contains no trailing pad. -/
theorem grouped_weight_slice (idx experts pitch bytes matrix : Nat)
    (id : idx < experts) (extent : (experts - 1) * pitch + matrix ≤ bytes) :
    idx * pitch + matrix ≤ bytes := by
  exact Nat.le_trans (Nat.add_le_add_right (Nat.mul_le_mul_right pitch (by omega)) matrix) extent

/-- A local hit index writes a full row inside its own output slice.
    In particular, output uses the hit index even when several descriptors
    select the same input token. -/
theorem grouped_row_bounds (first count total localHit cols : Nat)
    (span : first + count ≤ total) (pos : localHit < count) :
    first * cols ≤ (first + localHit) * cols ∧
    (first + localHit) * cols + cols ≤ total * cols := by
  constructor
  · exact Nat.mul_le_mul_right cols (by omega)
  · rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right cols (by omega)

/-- Host workspace layout for grouped gate/up, SwiGLU, quantized inputs,
    scales, bias and routes. The two independent chunk limits bound bytes. -/
theorem grouped_scratch_bound (chunk ei : Nat)
    (rowLimit : chunk ≤ 4096) (cellLimit : chunk * ei ≤ 2097152) :
    8 * chunk + 13 * (chunk * ei) + 8 * (chunk * ei / 64) < 28 * 1024 * 1024 := by
  omega

end LeanInfer.Proofs
