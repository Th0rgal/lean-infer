import LeanInfer.Spec
import LeanInfer.Hexagon.Lower

namespace LeanInfer.Proofs

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
open LeanInfer.Hexagon
open LeanNative.Backend.LLVMAst

/-!
# Wave 1 Two-Sided Negative Mutants

Each mutant is a realistic variant of a genuine planner / lowering output
(same shapes and magnitudes as the Qwen4 Hexagon plans), with exactly one
load-bearing clause violated. Every theorem is a pure kernel refutation
over concrete literals.
-/

def hexagonTarget : TargetProfile := TargetProfile.sm8750HexagonV79

/-! ## 1–2. SRAM arena mutants -/

/-- Arena with `planQwen4HexagonVtcm` magnitudes, but `dmaPongB` starts
    strictly inside `dmaPingA` instead of after `dmaPingA` plus guard. -/
def overlappingPingPongMutant : SramArenaPlan :=
  { activationResidual := { offset := 0, byteLen := 1048576 }
    dmaPingA := { offset := 1048704, byteLen := 1835008 }
    dmaPongB := { offset := 1049728, byteLen := 1835008 }
    deltaNetState := { offset := 6000000, byteLen := 1114112 }
    qsaScratchAndRouter := { offset := 7200000, byteLen := 1155392 }
    guardBytes := 128
    totalBytes := 8388608
    prologueLoadSlice := { offset := 1048704, byteLen := 1835008 }
    prologueChannel := 0
    numActiveExperts := 2
    pingPongSteps := buildPingPongSteps
      { offset := 1048704, byteLen := 1835008 }
      { offset := 1049728, byteLen := 1835008 } 2 }

theorem overlappingPingPongMutant_not_sound :
    ¬ SramArenaSound hexagonTarget overlappingPingPongMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
    hsep, _, _, _, _, _, _⟩ := h
  simp only [SlicesSeparatedBy, SramSlice.endOffset, overlappingPingPongMutant] at hsep
  omega

/-- Arena whose five regions touch exactly (`next.offset = prev.endOffset`),
    so there are 0 guard bytes between neighbours, while `guardBytes = 128`
    and the target requires a 128-byte guard. -/
def missingGuardBandMutant : SramArenaPlan :=
  { activationResidual := { offset := 0, byteLen := 1048576 }
    dmaPingA := { offset := 1048576, byteLen := 1835008 }
    dmaPongB := { offset := 2883584, byteLen := 1835008 }
    deltaNetState := { offset := 4718592, byteLen := 1114112 }
    qsaScratchAndRouter := { offset := 5832704, byteLen := 2555392 }
    guardBytes := 128
    totalBytes := 8388608
    prologueLoadSlice := { offset := 1048576, byteLen := 1835008 }
    prologueChannel := 0
    numActiveExperts := 2
    pingPongSteps := buildPingPongSteps
      { offset := 1048576, byteLen := 1835008 }
      { offset := 2883584, byteLen := 1835008 } 2 }

theorem missingGuardBandMutant_not_sound :
    ¬ SramArenaSound hexagonTarget missingGuardBandMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, hsep, _, _, _, _, _, _, _, _, _, _⟩ := h
  simp only [SlicesSeparatedBy, SramSlice.endOffset, missingGuardBandMutant] at hsep
  omega

/-! ## 3–5. VA-bank mutants -/

def mutantTensors : List WeightTensorDesc :=
  [ { name := "blk.0.attn_q.weight", layerIdx := 0, byteLen := 4096 }
  , { name := "blk.0.attn_k.weight", layerIdx := 0, byteLen := 4096 } ]

/-- Two distinct tensors aliased onto exactly the same bank slot. -/
def aliasedBankBindingsMutant : VaBankPlan :=
  { banks :=
      [ { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 0
          totalBytes := 8192, residency := .pinnedRpcmem } ]
    bindings :=
      [ { tensorName := "blk.0.attn_q.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 }
      , { tensorName := "blk.0.attn_k.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 } ]
    pinnedBytes := 8192
    totalBytes := 8192 }

theorem aliasedBankBindingsMutant_not_sound :
    ¬ VaBankPlanSound hexagonTarget mutantTensors aliasedBankBindingsMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, hpair, _⟩ := h
  obtain ⟨hforall, _⟩ := List.pairwise_cons.mp hpair
  have hdisj := hforall
    { tensorName := "blk.0.attn_k.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 }
    (by simp)
  unfold BindingsDisjointInBank at hdisj
  have hboth := hdisj (by rfl)
  simp only [] at hboth
  omega

/-- Bank is genuinely pinned, but the plan forges `pinnedBytes := 0`. -/
def forgedPinnedBytesMutant : VaBankPlan :=
  { banks :=
      [ { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 0
          totalBytes := 8192, residency := .pinnedRpcmem } ]
    bindings :=
      [ { tensorName := "blk.0.attn_q.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 }
      , { tensorName := "blk.0.attn_k.weight", layerIdx := 0, bankId := 0, offset := 4096, byteLen := 4096 } ]
    pinnedBytes := 0
    totalBytes := 8192 }

theorem forgedPinnedBytesMutant_not_sound :
    ¬ VaBankPlanSound hexagonTarget mutantTensors forgedPinnedBytesMutant := by
  intro h
  obtain ⟨_, _, _, _, hpin, _, _, _, _, _⟩ := h
  simp only [forgedPinnedBytesMutant, sumPinnedBankBytes, List.foldl] at hpin
  omega

def signedOverflowBank : VaBank :=
  { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 0
    totalBytes := 2147487744, residency := .pagedOdirectRing }

/-- Single 32-bit bank whose `totalBytes` (2147487744, 4096-aligned and below
    the VA window) exceeds the signed i32 ceiling 2147483647. -/
def signedI32OverflowBankMutant : VaBankPlan :=
  { banks := [signedOverflowBank]
    bindings :=
      [ { tensorName := "blk.0.attn_q.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 } ]
    pinnedBytes := 0
    totalBytes := 2147487744 }

def signedOverflowTensors : List WeightTensorDesc :=
  [ { name := "blk.0.attn_q.weight", layerIdx := 0, byteLen := 4096 } ]

theorem signedI32OverflowBankMutant_not_sound :
    ¬ VaBankPlanSound hexagonTarget signedOverflowTensors signedI32OverflowBankMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, hbank, _, _⟩ := h
  have hmem := hbank signedOverflowBank (by simp [signedI32OverflowBankMutant])
  obtain ⟨_, _, _, hle⟩ := hmem
  have h32 : hexagonTarget.pointerBits ≤ 32 := by decide
  have hbound := hle h32
  simp only [signedOverflowBank] at hbound
  omega

/-! ## 6–7. DirectIo mutants -/

def engramHook : EngramHookSpec :=
  { anchorLayer := 1
    numHashHeads := 16
    numRows := 120
    embedDim := 128
    rowPackedBytes := 64
    slotAlignBytes := 64
    rowsPerPage := 60
    pageBytes := 4096 }

def engramFileBytes : Nat := 8192

/-- Row 61 lives in page 1, slot 1; the mutant claims slot 0. -/
def wrongSlotDirectIoMutant : DirectIoReadReq :=
  { headIdx := 0
    rowIdx := 61
    bufferAlign := 4096
    pageOffset := 4096
    byteLen := 4096
    inPageSlot := 0
    slotByteOff := 0
    slotByteLen := 64 }

theorem wrongSlotDirectIoMutant_not_sound :
    ¬ DirectIoReadSound engramHook engramFileBytes wrongSlotDirectIoMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hslot, _, _, _, _, _, _⟩ := h
  simp only [wrongSlotDirectIoMutant, engramHook] at hslot
  omega

/-- Otherwise exact request for row 61, but the user buffer is only 16-aligned. -/
def unalignedBufferDirectIoMutant : DirectIoReadReq :=
  { headIdx := 0
    rowIdx := 61
    bufferAlign := 16
    pageOffset := 4096
    byteLen := 4096
    inPageSlot := 1
    slotByteOff := 64
    slotByteLen := 64 }

theorem unalignedBufferDirectIoMutant_not_sound :
    ¬ DirectIoReadSound engramHook engramFileBytes unalignedBufferDirectIoMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, halign, _, _, _, _, _, _, _, _, _, _⟩ := h
  simp only [unalignedBufferDirectIoMutant, ufsDirectPageAlign] at halign
  omega

/-! ## 8–9. Freestanding Hexagon module mutants -/

def allocaFn : LLVMFn :=
  { name := "linfer_cdsp_fused_layer_step"
    retTy := .int .i32
    params := [{ name := "vtcm_base", ty := .ptr 0 }]
    blocks := [{ label := "entry"
                 body := [.alloca "scratch" (.int .i32) 4]
                 term := .ret (some (.int .i32, .constInt .i32 0)) }] }

def allocaBlock : LLVMBlock :=
  { label := "entry"
    body := [.alloca "scratch" (.int .i32) 4]
    term := .ret (some (.int .i32, .constInt .i32 0)) }

def allocaInHexagonMutant : LLVMModule :=
  { dataLayout := hexagonTarget.llvmDataLayout
    triple := hexagonTarget.llvmTriple
    globals := []
    externs := []
    fns := [allocaFn] }

theorem allocaInHexagonMutant_rejected :
    isFreestandingHexagonModule hexagonTarget cdspLeafExterns allocaInHexagonMutant = false ∧
    ¬ FreestandingCDSPModuleSound hexagonTarget cdspLeafExterns allocaInHexagonMutant := by
  constructor
  · simp [isFreestandingHexagonModule, allocaInHexagonMutant, allocaFn,
      isAllowedCDSPInstr, hexagonTarget, TargetProfile.sm8750HexagonV79]
  · intro h
    obtain ⟨_, _, _, _, _, hall⟩ := h
    have hallowed := hall allocaFn (by simp [allocaInHexagonMutant]) allocaBlock
      (by simp [allocaFn, allocaBlock]) (.alloca "scratch" (.int .i32) 4) (by simp [allocaBlock])
    exact hallowed

def mallocFn : LLVMFn :=
  { name := "linfer_cdsp_fused_layer_step"
    retTy := .int .i32
    params := [{ name := "vtcm_base", ty := .ptr 0 }]
    blocks := [{ label := "entry"
                 body := [.call none .void "malloc" [(.int .i32, .constInt .i32 128)]]
                 term := .ret (some (.int .i32, .constInt .i32 0)) }] }

def mallocBlock : LLVMBlock :=
  { label := "entry"
    body := [.call none .void "malloc" [(.int .i32, .constInt .i32 128)]]
    term := .ret (some (.int .i32, .constInt .i32 0)) }

def unlistedExternHexagonMutant : LLVMModule :=
  { dataLayout := hexagonTarget.llvmDataLayout
    triple := hexagonTarget.llvmTriple
    globals := []
    externs := []
    fns := [mallocFn] }

theorem unlistedExternHexagonMutant_rejected :
    isFreestandingHexagonModule hexagonTarget cdspLeafExterns unlistedExternHexagonMutant = false ∧
    ¬ FreestandingCDSPModuleSound hexagonTarget cdspLeafExterns unlistedExternHexagonMutant := by
  constructor
  · simp [isFreestandingHexagonModule, unlistedExternHexagonMutant, mallocFn,
      isAllowedCDSPInstr, cdspLeafExterns, hexagonTarget, TargetProfile.sm8750HexagonV79]
  · intro h
    obtain ⟨_, _, _, _, _, hall⟩ := h
    have hallowed := hall mallocFn (by simp [unlistedExternHexagonMutant]) mallocBlock
      (by simp [mallocFn, mallocBlock])
      (.call none .void "malloc" [(.int .i32, .constInt .i32 128)]) (by simp [mallocBlock])
    unfold AllowedCDSPInstr at hallowed
    rcases hallowed with ⟨fn, hfn, hname, -⟩ | ⟨ext, hext, hname, -⟩
    · simp only [unlistedExternHexagonMutant, List.mem_cons, List.not_mem_nil, or_false] at hfn
      obtain rfl := hfn
      exact absurd hname (by decide)
    · have hne : ext.name ≠ "malloc" := by
        simp only [cdspLeafExterns, List.mem_cons, List.not_mem_nil, or_false] at hext
        rcases hext with h | h | h | h | h | h | h | h <;>
          · rw [h]; decide
      exact hne hname

end LeanInfer.Proofs
