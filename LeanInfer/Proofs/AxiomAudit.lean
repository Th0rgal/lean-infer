import Lean
import LeanInfer.Proofs.Basic
import LeanInfer.Proofs.SramProofs
import LeanInfer.Proofs.VaBankProofs
import LeanInfer.Proofs.DirectIoProofs
import LeanInfer.Proofs.HexagonFreestandingProofs
import LeanInfer.Proofs.Mutants
import LeanInfer.Proofs.SwizzleProofs
import LeanInfer.Proofs.Wave2Proofs

/-!
# In-Kernel Transitive Axiom Gate (`LeanInfer.Proofs.AxiomAudit`)

`#verify_lean_infer_axioms_all` runs `Lean.collectAxioms` at compile time on **every constant**
defined in an imported `LeanInfer.*` module, selected by defining module: theorems, definitions,
opaques, private and compiler-generated declarations. It is invoked from `LeanInferProofs.lean`
after every proof module is imported, and `linfer lint` fails if any `LeanInfer/Proofs/*.lean`
file is not imported there. The hand lists below are a required minimum: each must exist and be
found by the enumeration. Compilation fails unless every constant depends only on
`[propext, Classical.choice, Quot.sound]`.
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
  , ``LeanInfer.Proofs.storageIdx_roundTrip
  , ``LeanInfer.Proofs.tileStorageSwizzleEquiv_holds
  , ``LeanInfer.Proofs.multiSuperTileGemvEquiv_holds
  , ``LeanInfer.Proofs.multiSuperTileGemvHmx_eq_ref
  , ``LeanInfer.Proofs.zeroPadInert_holds
  , ``LeanInfer.Proofs.hq4_roundTrip
  , ``LeanInfer.Proofs.hq2_roundTrip
  , ``LeanInfer.Proofs.hq3_roundTrip
  , ``LeanInfer.Proofs.fwht_selfAdjoint
  , ``LeanInfer.Proofs.colMajorStorageMutant_not_roundTrip
  , ``LeanInfer.Proofs.hq4SwappedMutant_not_roundTrip
  , ``LeanInfer.Proofs.hq3DroppedPlaneMutant_not_roundTrip
  , ``LeanInfer.Proofs.lowerButterflyMutant_not_selfAdjoint
  , ``LeanInfer.Proofs.colMajorStorageMutant_not_swizzleEquiv
  , ``LeanInfer.Proofs.swappedHalfRowDotMutant_not_gemvEquiv
  , ``LeanInfer.Proofs.hq2SwappedPlaneMutant_not_roundTrip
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

elab "#verify_lean_infer_axioms" : command => do
  verifyPureKernelAxioms "Wave 1" wave1PureKernelTheorems

elab "#verify_lean_infer_axioms_wave2" : command => do
  verifyPureKernelAxioms "Wave 2" wave2PureKernelTheorems

/-- Audit every constant of every imported `LeanInfer.*` module. Theorems, definitions, opaques,
    private and generated declarations alike must depend only on the three standard principles.
    The hand lists are a required minimum and must be found by the enumeration. -/
elab "#verify_lean_infer_axioms_all" : command => do
  let env ← getEnv
  let all := enumerateLeanInferConstants env
  for thm in wave1PureKernelTheorems ++ wave2PureKernelTheorems do
    if !all.contains thm then
      throwError "[AxiomAudit] required theorem {thm} not found by enumeration"
  let mut nThm : Nat := 0
  for n in all do
    if let some (.thmInfo _) := env.find? n then nThm := nThm + 1
    let axs ← liftCoreM <| Lean.collectAxioms n
    for ax in axs do
      if !allowedPureKernelPrinciples.contains ax then
        throwError "[AxiomAudit] {n} depends on non-standard principle {ax}"
  logInfo s!"[AxiomAudit] Verified all {all.size} constants ({nThm} theorems) of {(leanInferModules env).size} LeanInfer modules (only propext, Classical.choice, Quot.sound)"

#verify_lean_infer_axioms
#verify_lean_infer_axioms_wave2

end LeanInfer.Proofs
