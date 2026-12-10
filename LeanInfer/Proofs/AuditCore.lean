import Lean

/-!
# Axiom-audit core

Import-free (apart from `Lean`) audit primitives shared by `LeanInfer.Proofs.AxiomAudit` and the
`LeanInferAudit` roots. It imports no `LeanInfer` module, so an audit root can import exactly one
executable closure (every `lean_exe` root defines the root-namespace `main`).
-/

namespace LeanInfer.Proofs

open Lean Elab Command

/-- The only principles any `LeanInfer` constant may depend on. -/
def allowedPureKernelPrinciples : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

/-- Every constant **defined in a `LeanInfer.*` module** of the current environment, selected by its
    defining module (not by name), so private (`_private.…`), compiler-generated (`.eq_N`, `proof_N`)
    and out-of-namespace declarations are all included, as are definitions and opaques. -/
def enumerateLeanInferConstants (env : Environment) : Array Name := Id.run do
  let mut acc : Array Name := #[]
  for (n, _) in env.constants.map₁.toList do
    match env.getModuleIdxFor? n with
    | some idx =>
      match env.header.moduleNames[idx.toNat]? with
      | some m => if (`LeanInfer).isPrefixOf m then acc := acc.push n
      | none => pure ()
    | none => pure ()
  for (n, _) in env.constants.map₂.toList do
    acc := acc.push n
  return acc

/-- Modules whose constants are enumerated: every imported `LeanInfer.*` module plus the current one. -/
def leanInferModules (env : Environment) : Array Name :=
  env.header.moduleNames.filter (fun m => (`LeanInfer).isPrefixOf m)

/-- Audit every constant of every `LeanInfer.*` module in the import closure of the current file,
    without requiring the hand-listed theorems. Used by the `LeanInferAudit` roots, which each import
    one executable (every `lean_exe` root defines the root-namespace `main`, so no single file can
    import all of them). -/
elab "#verify_lean_infer_axioms_closure" : command => do
  let env ← getEnv
  let all := enumerateLeanInferConstants env
  for n in all do
    let axs ← liftCoreM <| Lean.collectAxioms n
    for ax in axs do
      if !allowedPureKernelPrinciples.contains ax then
        throwError "[AxiomAudit] {n} depends on non-standard principle {ax}"
  let mods := leanInferModules env
  logInfo s!"[AxiomAudit] Verified all {all.size} constants of {mods.size} LeanInfer modules: {mods.toList}"

end LeanInfer.Proofs
