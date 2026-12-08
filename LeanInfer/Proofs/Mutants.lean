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
# Wave 1 Two-Sided Negative Mutants (13 Load-Bearing Clause Refutations)

Each mutant is a realistic variant of a genuine planner / lowering output
(same shapes and magnitudes as the Qwen4 Hexagon plans), with load-bearing
clauses cleanly isolated and kernel-refuted (`0 sorryAx`, `0 native_decide`).
-/

def hexagonTarget : TargetProfile := TargetProfile.sm8750HexagonV79

/-! ## 1–3. SRAM arena & DMA ping-pong mutants -/

/-- Arena with `planQwen4HexagonVtcm` magnitudes and 128B-aligned slices,
    but `dmaPongB` starts strictly inside `dmaPingA` (`1049728 < 1048704 + 1835008`). -/
def overlappingPingPongMutant : SramArenaPlan :=
  { activationResidual := { offset := 0, byteLen := 1048576 }
    dmaPingA := { offset := 1048704, byteLen := 1835008 }
    dmaPongB := { offset := 1049728, byteLen := 1835008 }
    deltaNetState := { offset := 6000000, byteLen := 1114112 }
    qsaScratchAndRouter := { offset := 7200000, byteLen := 1155456 }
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
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
    hsep, _, _, _, _, _, _⟩ := h
  simp only [SlicesSeparatedBy, SramSlice.endOffset, overlappingPingPongMutant] at hsep
  omega

/-- Arena whose five regions touch (`next.offset = prev.endOffset`, 0 guard bytes),
    violating the 128-byte HVX inter-region guard band requirement. -/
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
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hsep, _, _, _, _, _, _, _, _, _, _⟩ := h
  simp only [SlicesSeparatedBy, SramSlice.endOffset, missingGuardBandMutant] at hsep
  omega

def badPrefetchChStep0 : DmaPingPongStep :=
  { stepIdx := 0
    activeExpertSlot := 0
    waitDmaChannel := 0
    prefetchSlot? := some 1
    prefetchChannel? := some 0  -- collides with active waitDmaChannel 0 instead of channel 1!
    computeReadSlice := { offset := 1048704, byteLen := 1835008 }
    dmaWriteSlice := { offset := 2883840, byteLen := 1835008 } }

def goodStep1 : DmaPingPongStep :=
  { stepIdx := 1
    activeExpertSlot := 1
    waitDmaChannel := 1
    prefetchSlot? := none
    prefetchChannel? := none
    computeReadSlice := { offset := 2883840, byteLen := 1835008 }
    dmaWriteSlice := { offset := 1048704, byteLen := 1835008 } }

/-- Valid 8 MiB guard-separated arena where step 0 submits its async prefetch on DMA channel 0
    (colliding with `waitDmaChannel = 0`) instead of alternating to channel 1. -/
def wrongPrefetchChannelMutant : SramArenaPlan :=
  { activationResidual := { offset := 0, byteLen := 1048576 }
    dmaPingA := { offset := 1048704, byteLen := 1835008 }
    dmaPongB := { offset := 2883840, byteLen := 1835008 }
    deltaNetState := { offset := 4718976, byteLen := 1114112 }
    qsaScratchAndRouter := { offset := 5833216, byteLen := 2555392 }
    guardBytes := 128
    totalBytes := 8388608
    prologueLoadSlice := { offset := 1048704, byteLen := 1835008 }
    prologueChannel := 0
    numActiveExperts := 2
    pingPongSteps := [badPrefetchChStep0, goodStep1] }

theorem wrongPrefetchChannelMutant_not_sound :
    ¬ SramArenaSound hexagonTarget wrongPrefetchChannelMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsteps⟩ := h
  have hs0 := hsteps badPrefetchChStep0 (by simp [wrongPrefetchChannelMutant])
  obtain ⟨_, _, _, _, _, _, hch, _, _, _, _⟩ := hs0
  simp [badPrefetchChStep0, wrongPrefetchChannelMutant] at hch

/-! ## 4–7. VA-bank mutants -/

def mutantTensors : List WeightTensorDesc :=
  [ { name := "blk.0.attn_q.weight", layerIdx := 0, byteLen := 4096 }
  , { name := "blk.0.attn_k.weight", layerIdx := 0, byteLen := 4096 } ]

/-- Two distinct tensors aliased onto `[0, 4096)` inside bank 0. -/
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
  obtain ⟨_, _, _, _, _, _, _, _, _, hpair, _⟩ := h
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
  obtain ⟨_, _, _, _, _, hpin, _, _, _, _, _⟩ := h
  simp only [forgedPinnedBytesMutant, sumPinnedBankBytes, List.foldl] at hpin
  omega

/-- 32-bit target with a permissive 3 GiB `vaWindowBytes`, isolating strictly the `< 2^31` signed `i32` clause. -/
def wideVa32Target : TargetProfile :=
  { hexagonTarget with vaWindowBytes := 3221225472 }

def signedOverflowBank : VaBank :=
  { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 0
    totalBytes := 2147487744, residency := .pagedOdirectRing }

/-- Single 32-bit bank whose `totalBytes` (`2147487744`, 4096-aligned and `< wideVa32Target.vaWindowBytes`)
    exceeds the signed `i32` ceiling `2147483647`. -/
def signedI32OverflowBankMutant : VaBankPlan :=
  { banks := [signedOverflowBank]
    bindings :=
      [ { tensorName := "blk.0.attn_q.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 } ]
    pinnedBytes := 0
    totalBytes := 2147487744 }

def signedOverflowTensors : List WeightTensorDesc :=
  [ { name := "blk.0.attn_q.weight", layerIdx := 0, byteLen := 4096 } ]

theorem signedI32OverflowBankMutant_not_sound :
    ¬ VaBankPlanSound wideVa32Target signedOverflowTensors signedI32OverflowBankMutant := by
  intro h
  obtain ⟨_, _, _, _, _, _, _, _, hbank, _, _⟩ := h
  have hmem := hbank signedOverflowBank (by simp [signedI32OverflowBankMutant])
  obtain ⟨_, _, _, _, hle⟩ := hmem
  have h32 : wideVa32Target.pointerBits ≤ 32 := by decide
  have hbound := hle h32
  simp only [signedOverflowBank] at hbound
  omega

/-- Two distinct VA banks (`bankId = 0` and `bankId = 1`) with aliased `hostFileOffset := 0`. -/
def forgedHostOffsetMutant : VaBankPlan :=
  { banks :=
      [ { bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := 0
          totalBytes := 4096, residency := .pinnedRpcmem }
      , { bankId := 1, firstLayer := 1, lastLayer := 1, hostFileOffset := 0
          totalBytes := 4096, residency := .pinnedRpcmem } ]
    bindings :=
      [ { tensorName := "blk.0.attn_q.weight", layerIdx := 0, bankId := 0, offset := 0, byteLen := 4096 }
      , { tensorName := "blk.0.attn_k.weight", layerIdx := 0, bankId := 1, offset := 0, byteLen := 4096 } ]
    pinnedBytes := 8192
    totalBytes := 8192 }

theorem forgedHostOffsetMutant_not_sound :
    ¬ VaBankPlanSound hexagonTarget mutantTensors forgedHostOffsetMutant := by
  intro h
  obtain ⟨_, _, _, _, hbpw, _, _, _, _, _, _⟩ := h
  obtain ⟨hforall, _⟩ := List.pairwise_cons.mp hbpw
  have hdisj := hforall
    { bankId := 1, firstLayer := 1, lastLayer := 1, hostFileOffset := 0
      totalBytes := 4096, residency := .pinnedRpcmem }
    (by simp)
  unfold BanksDisjointInFile at hdisj
  simp only [] at hdisj
  omega

/-! ## 8–10. DirectIo mutants -/

def engramHook : EngramHookSpec :=
  { anchorLayer := 1
    numHashHeads := 16
    numRows := 120
    embedDim := 128
    rowPackedBytes := 64
    slotAlignBytes := 64
    rowsPerPage := 60
    scaleBytesPerRow := 4
    headerBytes := 16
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
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hslot, _, _, _, _, _, _, _⟩ := h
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
  obtain ⟨_, _, _, _, _, _, _, _, halign, _, _, _, _, _, _, _, _, _, _, _⟩ := h
  simp only [unalignedBufferDirectIoMutant, ufsDirectPageAlign] at halign
  omega

/-- Malformed hook packing 64 rows x 64 B = 4096 B into a 4096 B page, clobbering the
    240 B FP16 scales and 16 B CRC32 header. -/
def clobberingMetadataHook : EngramHookSpec :=
  { engramHook with rowsPerPage := 64 }

def clobberingMetadataReq : DirectIoReadReq :=
  { headIdx := 0
    rowIdx := 63
    bufferAlign := 4096
    pageOffset := 0
    byteLen := 4096
    inPageSlot := 63
    slotByteOff := 4032
    slotByteLen := 64 }

theorem clobberingMetadataDirectIoMutant_not_sound :
    ¬ DirectIoReadSound clobberingMetadataHook engramFileBytes clobberingMetadataReq := by
  intro h
  obtain ⟨_, _, _, _, hmeta, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩ := h
  simp only [clobberingMetadataHook, engramHook] at hmeta
  omega

/-! ## 11–13. Freestanding Hexagon module mutants -/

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

def mallocExtern : LLVMExtern :=
  { name := "malloc", retTy := .void, paramTys := [.int .i32] }

def mallocFn : LLVMFn :=
  { name := "linfer_cdsp_fused_layer_step"
    retTy := .int .i32
    params := [{ name := "vtcm_base", ty := .ptr 0 }]
    blocks := [{ label := "entry"
                 body := [.call none .void "malloc" [(.int .i32, .constInt .i32 128)]]
                 term := .ret (some (.int .i32, .constInt .i32 0)) }] }

/-- Declares and calls non-allowlisted `"malloc"` extern. -/
def unlistedExternHexagonMutant : LLVMModule :=
  { dataLayout := hexagonTarget.llvmDataLayout
    triple := hexagonTarget.llvmTriple
    globals := []
    externs := [mallocExtern]
    fns := [mallocFn] }

theorem unlistedExternHexagonMutant_rejected :
    isFreestandingHexagonModule hexagonTarget cdspLeafExterns unlistedExternHexagonMutant = false ∧
    ¬ FreestandingCDSPModuleSound hexagonTarget cdspLeafExterns unlistedExternHexagonMutant := by
  constructor
  · simp [isFreestandingHexagonModule, unlistedExternHexagonMutant, mallocExtern,
      cdspLeafExterns, hexagonTarget, TargetProfile.sm8750HexagonV79]
  · intro h
    obtain ⟨_, _, _, _, hexts, _⟩ := h
    have hmem := hexts mallocExtern (by simp [unlistedExternHexagonMutant])
    have hne : mallocExtern.name ≠ "malloc" := by
      simp only [cdspLeafExterns, List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 <;>
        · rw [h1]; decide
    exact hne rfl

def undeclaredDmaCall : LLVMInstr :=
  .call none .void "linfer_vtcm_dma_transfer" [
    (.ptr 0, .reg "vtcm_base"),
    (.ptr 0, .reg "vtcm_base"),
    (.int .i32, .constInt .i32 0),
    (.int .i32, .constInt .i32 0),
    (.int .i32, .constInt .i32 0),
    (.int .i32, .constInt .i32 0),
    (.int .i32, .constInt .i32 0)
  ] .ccc

def undeclaredExternBlock : LLVMBlock :=
  { label := "entry"
    body := [undeclaredDmaCall]
    term := .ret (some (.int .i32, .constInt .i32 0)) }

def undeclaredExternFn : LLVMFn :=
  { name := "linfer_cdsp_fused_layer_step"
    retTy := .int .i32
    params := [{ name := "vtcm_base", ty := .ptr 0 }]
    blocks := [undeclaredExternBlock] }

/-- Calls an allowlisted CDSP symbol (`linfer_vtcm_dma_transfer`) WITHOUT declaring it in `m.externs`. -/
def undeclaredExternHexagonMutant : LLVMModule :=
  { dataLayout := hexagonTarget.llvmDataLayout
    triple := hexagonTarget.llvmTriple
    globals := []
    externs := []
    fns := [undeclaredExternFn] }

theorem undeclaredExternHexagonMutant_rejected :
    isFreestandingHexagonModule hexagonTarget cdspLeafExterns undeclaredExternHexagonMutant = false ∧
    ¬ FreestandingCDSPModuleSound hexagonTarget cdspLeafExterns undeclaredExternHexagonMutant := by
  constructor
  · simp [isFreestandingHexagonModule, undeclaredExternHexagonMutant, undeclaredExternFn,
      undeclaredExternBlock, undeclaredDmaCall, isAllowedCDSPInstr, hexagonTarget,
      TargetProfile.sm8750HexagonV79]
  · intro h
    obtain ⟨_, _, _, _, _, hall⟩ := h
    have hallowed := hall undeclaredExternFn (by simp [undeclaredExternHexagonMutant])
      undeclaredExternBlock (by simp [undeclaredExternFn]) undeclaredDmaCall
      (by simp [undeclaredExternBlock])
    unfold AllowedCDSPInstr undeclaredDmaCall at hallowed
    rcases hallowed with ⟨fn, hfn, hname, -⟩ | ⟨ext, hext, -⟩
    · simp only [undeclaredExternHexagonMutant, List.mem_singleton] at hfn
      subst hfn
      exact absurd hname (by decide)
    · simp [undeclaredExternHexagonMutant] at hext

end LeanInfer.Proofs
