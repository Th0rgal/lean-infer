import Lean
import LeanInfer.Proofs.Basic
import LeanInfer.Proofs.SramProofs
import LeanInfer.Proofs.VaBankProofs
import LeanInfer.Proofs.DirectIoProofs
import LeanInfer.Proofs.HexagonFreestandingProofs
import LeanInfer.Proofs.Mutants
import LeanInfer.Proofs.SwizzleProofs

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

def wave2PureKernelTheorems : List Name :=
  [ ``LeanInfer.Proofs.sumFin_congr
  , ``LeanInfer.Proofs.sumFin_add
  , ``LeanInfer.Proofs.sumFin_grid
  , ``LeanInfer.Proofs.sumFin_mul
  , ``LeanInfer.Proofs.chunk32_eq_fin
  , ``LeanInfer.Proofs.hmxSubtile32x32CroutonRow_eq
  , ``LeanInfer.Proofs.hmxFourSubtileRowDot_eq_superTileRowDot
  , ``LeanInfer.Proofs.tileSwizzleEquiv_holds
  , ``LeanInfer.Proofs.fwht_add
  , ``LeanInfer.Proofs.fwht_sub
  , ``LeanInfer.Proofs.fwht_scale
  , ``LeanInfer.Proofs.fwht_fwht
  , ``LeanInfer.Proofs.fwhtInvolution_holds
  , ``LeanInfer.Proofs.hvec_dot_butterfly
  , ``LeanInfer.Proofs.fwht_dot
  , ``LeanInfer.Proofs.fwhtInnerProductInvariant_holds
  ]

def verifyPureKernelAxioms (label : String) (thms : List Name) : CommandElabM Unit := do
  let env ← getEnv
  let mut seen : List Name := []
  for thm in thms do
    if seen.contains thm then
      throwError "[AxiomAudit] duplicate theorem entry {thm}"
    seen := thm :: seen
    if !env.contains thm then
      throwError "[AxiomAudit] missing theorem {thm}"
    let axs ← liftCoreM <| Lean.collectAxioms thm
    for ax in axs do
      if !allowedPureKernelPrinciples.contains ax then
        throwError "[AxiomAudit] theorem {thm} depends on non-standard principle {ax}"
  logInfo m!"[AxiomAudit] Verified {thms.length} {label} pure-kernel theorems (only propext, Classical.choice, Quot.sound)"

elab "#verify_lean_infer_axioms" : command => do
  verifyPureKernelAxioms "Wave 1" wave1PureKernelTheorems

elab "#verify_lean_infer_axioms_wave2" : command => do
  verifyPureKernelAxioms "Wave 2" wave2PureKernelTheorems

#verify_lean_infer_axioms
#verify_lean_infer_axioms_wave2

end LeanInfer.Proofs
