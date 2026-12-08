import LeanInfer.Spec

namespace LeanInfer.Proofs

theorem slicesDisjoint_symm {a b : LeanInfer.Planner.SramSlice}
    (h : LeanInfer.Spec.SlicesDisjoint a b) :
    LeanInfer.Spec.SlicesDisjoint b a := by
  cases h with
  | inl h1 => exact Or.inr h1
  | inr h2 => exact Or.inl h2

end LeanInfer.Proofs
