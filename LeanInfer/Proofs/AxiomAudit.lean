import Lean
import LeanInfer.Proofs.Basic
import LeanInfer.Proofs.SramProofs
import LeanInfer.Proofs.VaBankProofs
import LeanInfer.Proofs.DirectIoProofs
import LeanInfer.Proofs.HexagonFreestandingProofs
import LeanInfer.Proofs.Mutants

/-!
# In-Kernel Transitive Axiom Gate (`LeanInfer.Proofs.AxiomAudit`)

Executes `Lean.collectAxioms` at compile time across every Wave 1 soundness, non-vacuity,
validator-iff, freestanding lowering, and two-sided negative mutant refutation theorem.
Fails compilation unless every listed theorem depends exclusively on Lean's three standard
propositional/quotient/choice principles (`[propext, Classical.choice, Quot.sound]`).
-/

namespace LeanInfer.Proofs

open Lean Elab Command

def wave1PureKernelTheorems : List Name :=
  [ ``LeanInfer.Proofs.slicesDisjoint_symm
  , ``LeanInfer.Proofs.planSramArena_sound
  , ``LeanInfer.Proofs.qwen4HexagonVtcm_sound
  , ``LeanInfer.Proofs.planVaBanks_sound
  , ``LeanInfer.Proofs.planVaBanks_sample_nonvacuous
  , ``LeanInfer.Proofs.planEngramPageRead_sound
  , ``LeanInfer.Proofs.qwen4EngramSample_nonvacuous
  , ``LeanInfer.Proofs.isFreestandingHexagonModule_iff_sound
  , ``LeanInfer.Proofs.lowerFusedLayerModule_sound
  , ``LeanInfer.Proofs.qwen4HexagonLower_nonvacuous
  , ``LeanInfer.Proofs.overlappingPingPongMutant_not_sound
  , ``LeanInfer.Proofs.missingGuardBandMutant_not_sound
  , ``LeanInfer.Proofs.wrongPrefetchChannelMutant_not_sound
  , ``LeanInfer.Proofs.aliasedBankBindingsMutant_not_sound
  , ``LeanInfer.Proofs.forgedPinnedBytesMutant_not_sound
  , ``LeanInfer.Proofs.signedI32OverflowBankMutant_not_sound
  , ``LeanInfer.Proofs.forgedHostOffsetMutant_not_sound
  , ``LeanInfer.Proofs.wrongSlotDirectIoMutant_not_sound
  , ``LeanInfer.Proofs.unalignedBufferDirectIoMutant_not_sound
  , ``LeanInfer.Proofs.clobberingMetadataDirectIoMutant_not_sound
  , ``LeanInfer.Proofs.allocaInHexagonMutant_rejected
  , ``LeanInfer.Proofs.unlistedExternHexagonMutant_rejected
  , ``LeanInfer.Proofs.undeclaredExternHexagonMutant_rejected
  ]

def allowedPureKernelPrinciples : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

elab "#verify_lean_infer_axioms" : command => do
  let env ← getEnv
  let mut seen : List Name := []
  for thm in wave1PureKernelTheorems do
    if seen.contains thm then
      throwError "[AxiomAudit] duplicate theorem entry {thm}"
    seen := thm :: seen
    if !env.contains thm then
      throwError "[AxiomAudit] missing theorem {thm}"
    let axs ← liftCoreM <| Lean.collectAxioms thm
    for ax in axs do
      if !allowedPureKernelPrinciples.contains ax then
        throwError "[AxiomAudit] theorem {thm} depends on non-standard principle {ax}"
  logInfo m!"[AxiomAudit] Verified {wave1PureKernelTheorems.length} Wave 1 pure-kernel theorems (only propext, Classical.choice, Quot.sound)"

#verify_lean_infer_axioms

end LeanInfer.Proofs
