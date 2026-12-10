import LeanInfer.Spec
import LeanInfer.Hexagon.Lower
import LeanInfer.Hexagon.EmitCli

namespace LeanInfer.Proofs

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
open LeanInfer.Hexagon
open LeanInfer.Contracts
open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

private theorem contains_eq_true_iff_mem {α : Type} [DecidableEq α] (l : List α) (x : α) :
    l.contains x = true ↔ x ∈ l := by
  simp

private theorem contains_eq_false_iff_not_mem {α : Type} [DecidableEq α] (l : List α) (x : α) :
    l.contains x = false ↔ x ∉ l := by
  rw [← Bool.not_eq_true, contains_eq_true_iff_mem]

private theorem isAllowedCDSPInstr_iff
    (m : LLVMModule) (ins : LLVMInstr) :
    isAllowedCDSPInstr m ins = true ↔ AllowedCDSPInstr m ins := by
  cases ins with
  | alloca _ _ _ =>
    simp [isAllowedCDSPInstr, AllowedCDSPInstr]
  | call _ retTy callee args _ =>
    simp [isAllowedCDSPInstr, AllowedCDSPInstr, Bool.or_eq_true, List.any_eq_true,
      Bool.and_eq_true, beq_iff_eq, and_assoc]
  | _ =>
    simp [isAllowedCDSPInstr, AllowedCDSPInstr]

private theorem nodup_of_bool_checker
    (f : List String → Bool)
    (hNil : f [] = true)
    (hCons : ∀ x xs, f (x :: xs) = (!(xs.contains x) && f xs))
    (l : List String) :
    f l = true ↔ l.Nodup := by
  induction l with
  | nil =>
    simp [hNil]
  | cons x xs ih =>
    rw [hCons, Bool.and_eq_true, Bool.not_eq_true', contains_eq_false_iff_not_mem, ih,
      List.nodup_cons]

theorem isFreestandingHexagonModule_iff_sound
    (target : TargetProfile)
    (allowed : List LLVMExtern)
    (m : LLVMModule) :
    isFreestandingHexagonModule target allowed m = true ↔
      FreestandingCDSPModuleSound target allowed m := by
  unfold isFreestandingHexagonModule FreestandingCDSPModuleSound
  simp only [Bool.and_eq_true, beq_iff_eq, List.isEmpty_iff, List.all_eq_true,
    contains_eq_true_iff_mem, isAllowedCDSPInstr_iff]
  constructor
  · rintro ⟨⟨⟨⟨⟨hTriple, hDL⟩, hGlob⟩, hNoDup⟩, hExts⟩, hFns⟩
    refine ⟨hTriple, hDL, hGlob, ?_, hExts, hFns⟩
    exact (nodup_of_bool_checker _ rfl (fun _ _ => rfl) _).mp hNoDup
  · rintro ⟨hTriple, hDL, hGlob, hNoDup, hExts, hFns⟩
    refine ⟨⟨⟨⟨⟨hTriple, hDL⟩, hGlob⟩, ?_⟩, hExts⟩, hFns⟩
    exact (nodup_of_bool_checker _ rfl (fun _ _ => rfl) _).mpr hNoDup

private theorem allowed_call_rmsnorm_fwht
    (m : LLVMModule)
    (hExt : cdspLeafExterns[0]! ∈ m.externs)
    (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m (.call none .void "linfer_hvx_rmsnorm_fwht" args .ccc) := by
  right
  exact ⟨cdspLeafExterns[0]!, hExt, rfl, rfl, hArgs.symm⟩

private theorem allowed_call_hmx_gemm_qtile
    (m : LLVMModule)
    (hExt : cdspLeafExterns[1]! ∈ m.externs)
    (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m (.call none .void "linfer_hmx_gemm_qtile" args .ccc) := by
  right
  exact ⟨cdspLeafExterns[1]!, hExt, rfl, rfl, hArgs.symm⟩

private theorem allowed_call_vtcm_dma_transfer
    (m : LLVMModule)
    (hExt : cdspLeafExterns[7]! ∈ m.externs)
    (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m (.call none .void "linfer_vtcm_dma_transfer" args .ccc) := by
  right
  exact ⟨cdspLeafExterns[7]!, hExt, rfl, rfl, hArgs.symm⟩

private theorem mem_pair_of_eq {α : Type} {x a b : α} {l : List α}
    (hEq : l = [a, b]) (hMem : x ∈ l) : x = a ∨ x = b := by
  subst hEq
  simpa using hMem

theorem lowerFusedLayerModule_sound
    (target : TargetProfile)
    (arena : SramArenaPlan)
    (batch : MicroBatch)
    (h rs ei eb : Nat)
    (m : LLVMModule)
    (hLow : lowerFusedLayerModule target arena batch h rs ei eb = some m) :
    FreestandingCDSPModuleSound target cdspLeafExterns m := by
  unfold lowerFusedLayerModule at hLow
  dsimp only at hLow
  split at hLow
  · cases hLow
  · split at hLow
    · cases hLow
    · injection hLow with hm
      subst hm
      refine ⟨rfl, rfl, rfl, ?_, ?_, ?_⟩
      · change (List.map (·.name) [cdspLeafExterns[0]!, cdspLeafExterns[1]!, cdspLeafExterns[7]!]).Nodup
        decide
      · intro ext hExt
        change ext ∈ [cdspLeafExterns[0]!, cdspLeafExterns[1]!, cdspLeafExterns[7]!] at hExt
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hExt
        rcases hExt with rfl | rfl | rfl <;> decide
      · intro fn hFn blk hBlk ins hIns
        have hE0 : cdspLeafExterns[0]! ∈ [cdspLeafExterns[0]!, cdspLeafExterns[1]!, cdspLeafExterns[7]!] := by simp
        have hE1 : cdspLeafExterns[1]! ∈ [cdspLeafExterns[0]!, cdspLeafExterns[1]!, cdspLeafExterns[7]!] := by simp
        have hE7 : cdspLeafExterns[7]! ∈ [cdspLeafExterns[0]!, cdspLeafExterns[1]!, cdspLeafExterns[7]!] := by simp
        simp only [List.mem_singleton] at hFn
        subst hFn
        simp only [List.mem_singleton] at hBlk
        subst hBlk
        simp only [List.mem_append] at hIns
        rcases hIns with hHdr | hStep
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hHdr
          rcases hHdr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · trivial
          · trivial
          · trivial
          · trivial
          · trivial
          · trivial
          · exact allowed_call_rmsnorm_fwht _ hE0 _ rfl
          · exact allowed_call_vtcm_dma_transfer _ hE7 _ rfl
        · rw [List.mem_flatMap] at hStep
          rcases hStep with ⟨⟨stepIdx, activeSlot, waitCh, prefetchSlot?, prefetchChannel?,
            computeReadSlice, dmaWriteSlice⟩, _, hStepIns⟩
          cases prefetchSlot? with
          | none =>
            rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
            · exact allowed_call_vtcm_dma_transfer _ hE7 _ rfl
            · exact allowed_call_hmx_gemm_qtile _ hE1 _ rfl
          | some nextSlot =>
            cases prefetchChannel? with
            | none =>
              rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
              · exact allowed_call_vtcm_dma_transfer _ hE7 _ rfl
              · exact allowed_call_hmx_gemm_qtile _ hE1 _ rfl
            | some nextCh =>
              rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
              · exact allowed_call_vtcm_dma_transfer _ hE7 _ rfl
              · exact allowed_call_hmx_gemm_qtile _ hE1 _ rfl

private theorem moeExtern_allowed :
    ∀ ext ∈ moeExterns, ext ∈ cdspLeafExterns := by
  decide

private theorem moeExtern_nodup : (moeExterns.map (·.name)).Nodup := by
  decide

private def moeAbi : List (String × LLVMType × List LLVMType) :=
  [ ("linfer_vtcm_dma_transfer", .void,
      [.ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32])
  , ("linfer_hvx_rmsnorm_fwht", .void,
      [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32])
  , ("linfer_hmx_gemm_qtile", .void,
      [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32])
  , ("linfer_hvx_swiglu_fwht", .void,
      [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32])
  , ("linfer_hvx_hc_weighted_accum", .void,
      [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32]) ]

private theorem moeAbi_in_externs (name : String) (ret : LLVMType) (params : List LLVMType)
    (h : (name, ret, params) ∈ moeAbi) :
    ∃ ext ∈ moeExterns, ext.name = name ∧ ext.retTy = ret ∧ ext.paramTys = params := by
  simp only [moeAbi, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ |
      ⟨rfl, rfl, rfl⟩
  · exact ⟨cdspLeafExterns[7]!, by simp [moeExterns], rfl, rfl, rfl⟩
  · exact ⟨cdspLeafExterns[0]!, by simp [moeExterns], rfl, rfl, rfl⟩
  · exact ⟨cdspLeafExterns[1]!, by simp [moeExterns], rfl, rfl, rfl⟩
  · exact ⟨cdspLeafExterns[3]!, by simp [moeExterns], rfl, rfl, rfl⟩
  · exact ⟨cdspLeafExterns[4]!, by simp [moeExterns], rfl, rfl, rfl⟩

private theorem moe_call_allowed (m : LLVMModule) (hExt : m.externs = moeExterns)
    (retTy : LLVMType) (name : String) (args : List (LLVMType × Operand))
    (hAbi : (name, retTy, args.map Prod.fst) ∈ moeAbi) :
    AllowedCDSPInstr m (.call none retTy name args .ccc) := by
  obtain ⟨ext, hIn, hname, hret, hparams⟩ := moeAbi_in_externs name retTy (args.map Prod.fst) hAbi
  refine Or.inr ⟨ext, ?_, hname, hret, hparams⟩
  simpa [hExt] using hIn

theorem lowerMoePingPongModule_sound
    (target : TargetProfile) (cfg : MoePingPongConfig) (expertIds : List Nat)
    (hidden interm : Nat) (m : LLVMModule)
    (h : lowerMoePingPongModule target cfg expertIds hidden interm = some m) :
    FreestandingCDSPModuleSound target cdspLeafExterns m := by
  unfold lowerMoePingPongModule at h
  dsimp only at h
  split at h
  · cases h
  · rename_i steps hSched
    split at h
    · cases h
    · injection h with hm
      subst hm
      refine ⟨rfl, rfl, rfl, moeExtern_nodup, ?_, ?_⟩
      · intro ext hmem
        exact moeExtern_allowed ext hmem
      · intro fn hFn blk hBlk ins hIns
        have hFn' : fn = moePingPongFn cfg steps hidden interm := by
          simpa [List.mem_singleton] using hFn
        subst hFn'
        have hBlk' : blk ∈ (moePingPongFn cfg steps hidden interm).blocks := hBlk
        simp only [moePingPongFn, List.mem_singleton] at hBlk'
        subst hBlk'
        simp only [List.mem_append, List.mem_flatMap] at hIns
        rcases hIns with hHdr | ⟨step, _, hStep⟩
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hHdr
          rcases hHdr with rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · trivial
          · trivial
          · trivial
          · trivial
          · trivial
          · trivial
          · trivial
        · rw [emitMoeStep, List.mem_append] at hStep
          rcases hStep with hDma | hCompute
          · cases hc : step.compute? <;> cases hp : step.prefetch?
            · simp [emitMoeDma, hc, hp] at hDma
            · simp [emitMoeDma, hc, hp] at hDma
              subst hDma
              exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
            · simp [emitMoeDma, hc, hp] at hDma
              subst hDma
              exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
            · simp [emitMoeDma, hc, hp] at hDma
              subst hDma
              exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
          · cases hcomp : step.compute?
            · simp [emitMoeCompute, hcomp] at hCompute
            · simp [emitMoeCompute, hcomp, List.mem_cons, List.not_mem_nil, or_false] at hCompute
              rcases hCompute with rfl | rfl | rfl | rfl | rfl | rfl
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])
              · exact moe_call_allowed _ rfl _ _ _ (by simp [moeAbi])

/-- Kernel-checked non-vacuity witness: canonical Qwen4 Hexagon VTCM arena lowers cleanly
    to a freestanding `hexagon-unknown-none-elf` `LLVMModule` satisfying `FreestandingCDSPModuleSound`. -/
theorem qwen4HexagonLower_nonvacuous :
    ∃ arena m,
      planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79 = some arena ∧
      lowerFusedLayerModule TargetProfile.sm8750HexagonV79 arena (.decodeTree 4) 2048 4 512 1277952 = some m ∧
      FreestandingCDSPModuleSound TargetProfile.sm8750HexagonV79 cdspLeafExterns m := by
  cases hArena : planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79 with
  | none =>
    exfalso
    simp [planQwen4HexagonVtcm, planSramArena, alignUp, TargetProfile.sm8750HexagonV79] at hArena
  | some arena =>
    cases hLow : lowerFusedLayerModule TargetProfile.sm8750HexagonV79 arena (.decodeTree 4) 2048 4 512 1277952 with
    | none =>
      exfalso
      revert arena hArena hLow
      decide
    | some m =>
      exact ⟨arena, m, rfl, hLow, lowerFusedLayerModule_sound _ _ _ _ _ _ _ _ hLow⟩

/-- `qwen4MoeCfg` (batch 8, hidden 2048, interm 512, distinct top-8) lowers. -/
theorem qwen4MoeLower_nonvacuous :
    ∃ m, lowerMoePingPongModule TargetProfile.sm8750HexagonV79 qwen4MoeCfg qwen4MoeIds
        qwen4MoeHidden qwen4MoeInterm = some m ∧
      FreestandingCDSPModuleSound TargetProfile.sm8750HexagonV79 cdspLeafExterns m := by
  cases hLow : lowerMoePingPongModule TargetProfile.sm8750HexagonV79 qwen4MoeCfg qwen4MoeIds
      qwen4MoeHidden qwen4MoeInterm with
  | none =>
    exfalso
    revert hLow
    decide
  | some m =>
    exact ⟨m, rfl, lowerMoePingPongModule_sound _ _ _ _ _ _ hLow⟩

/-- Slot B starts inside slot A. Same geometry as `VtcmMoeProofs.overlappingSlotsMutant`,
    on the emitter's batch-8 config. -/
def lowerOverlappingSlotsMutant : MoePingPongConfig :=
  { qwen4MoeCfg with slotBBase := 1024 * 1024 }

/-- Overlapping slots never produce a module: the scheduler rejects `cfg`. -/
theorem overlappingSlots_lower_none :
    lowerMoePingPongModule TargetProfile.sm8750HexagonV79 lowerOverlappingSlotsMutant qwen4MoeIds
      qwen4MoeHidden qwen4MoeInterm = none := by
  decide

/-- Packed expert weights do not fit in one 2 MB slot. -/
def lowerOverweightExpertMutant : MoePingPongConfig :=
  { qwen4MoeCfg with expertWeightBytes := 2 * 1024 * 1024 + 128 }

/-- An expert heavier than one slot never produces a module. -/
theorem overweightExpert_lower_none :
    lowerMoePingPongModule TargetProfile.sm8750HexagonV79 lowerOverweightExpertMutant qwen4MoeIds
      qwen4MoeHidden qwen4MoeInterm = none := by
  decide

/-- A repeated expert id never produces a module. -/
theorem duplicateExpertIds_lower_none :
    lowerMoePingPongModule TargetProfile.sm8750HexagonV79 qwen4MoeCfg
      [0, 0, 2, 3, 4, 5, 6, 7] qwen4MoeHidden qwen4MoeInterm = none := by
  decide

/-- Scratch smaller than the five BF16 buffers never produces a module.
    At batch 8, hidden 2048, interm 512 the five BF16 buffers are
    `32768 + 32768 + 8192 + 8192 + 32768 = 114688` bytes. 64 KiB is 128 B aligned and still
    inside VTCM, so `cfg.valid` holds, and `114688 > 65536` is what the footprint check refuses. -/
def tightScratchMutant : MoePingPongConfig :=
  { qwen4MoeCfg with actScratchBytes := 64 * 1024 }

theorem tightScratch_lower_none :
    lowerMoePingPongModule TargetProfile.sm8750HexagonV79 tightScratchMutant qwen4MoeIds
      qwen4MoeHidden qwen4MoeInterm = none := by
  decide

private theorem deltaNetExtern_allowed :
    ∀ ext ∈ deltaNetExterns, ext ∈ cdspLeafExterns := by
  decide

private theorem deltaNetExtern_nodup : (deltaNetExterns.map (·.name)).Nodup := by
  decide

private def deltaNetAbi : List (String × LLVMType × List LLVMType) :=
  [ ("linfer_hmx_deltanet_chunk", .void,
      [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32]) ]

private theorem deltaNetAbi_in_externs (name : String) (ret : LLVMType) (params : List LLVMType)
    (h : (name, ret, params) ∈ deltaNetAbi) :
    ∃ ext ∈ deltaNetExterns, ext.name = name ∧ ext.retTy = ret ∧ ext.paramTys = params := by
  simp only [deltaNetAbi, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨rfl, rfl, rfl⟩
  exact ⟨cdspLeafExterns[5]!, by simp [deltaNetExterns], rfl, rfl, rfl⟩

private theorem deltaNet_call_allowed (m : LLVMModule) (hExt : m.externs = deltaNetExterns)
    (retTy : LLVMType) (name : String) (args : List (LLVMType × Operand))
    (hAbi : (name, retTy, args.map Prod.fst) ∈ deltaNetAbi) :
    AllowedCDSPInstr m (.call none retTy name args .ccc) := by
  obtain ⟨ext, hIn, hname, hret, hparams⟩ :=
    deltaNetAbi_in_externs name retTy (args.map Prod.fst) hAbi
  refine Or.inr ⟨ext, ?_, hname, hret, hparams⟩
  simpa [hExt] using hIn

theorem lowerDeltaNetChunkModule_sound
    (target : TargetProfile) (cfg : DeltaNetVtcmConfig) (chunkTokens : Nat)
    (m : LLVMModule)
    (h : lowerDeltaNetChunkModule target cfg chunkTokens = some m) :
    FreestandingCDSPModuleSound target cdspLeafExterns m := by
  unfold lowerDeltaNetChunkModule at h
  dsimp only at h
  split at h
  · cases h
  · injection h with hm
    subst hm
    refine ⟨rfl, rfl, rfl, deltaNetExtern_nodup, ?_, ?_⟩
    · intro ext hmem
      exact deltaNetExtern_allowed ext hmem
    · intro fn hFn blk hBlk ins hIns
      have hFn' : fn = deltaNetChunkFn cfg chunkTokens := by
        simpa [List.mem_singleton] using hFn
      subst hFn'
      have hBlk' : blk ∈ (deltaNetChunkFn cfg chunkTokens).blocks := hBlk
      simp only [deltaNetChunkFn, List.mem_singleton] at hBlk'
      subst hBlk'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hIns
      rcases hIns with rfl | rfl | rfl | rfl | rfl
      · trivial
      · trivial
      · trivial
      · trivial
      · exact deltaNet_call_allowed _ rfl _ _ _ (by simp [deltaNetAbi])

/-- `qwen4DeltaNetCfg` lowers a 64-token chunk. The host, not this module, validates the MTP tree. -/
theorem qwen4DeltaNetLower_nonvacuous :
    ∃ m, lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 qwen4DeltaNetCfg
        qwen4DeltaNetChunkTokens = some m ∧
      FreestandingCDSPModuleSound TargetProfile.sm8750HexagonV79 cdspLeafExterns m := by
  cases hLow : lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 qwen4DeltaNetCfg
      qwen4DeltaNetChunkTokens with
  | none =>
    exfalso
    revert hLow
    decide
  | some m =>
    exact ⟨m, rfl, lowerDeltaNetChunkModule_sound _ _ _ _ hLow⟩

/-- `conv_state` starts inside the pinned state. -/
def lowerOverlappingDeltaNetMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with convStateBase := 512 * 1024 }

theorem overlappingDeltaNet_lower_none :
    lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 lowerOverlappingDeltaNetMutant
      qwen4DeltaNetChunkTokens = none := by
  decide

/-- A zero-length chunk is not a schedule. -/
theorem zeroChunk_lower_none :
    lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 qwen4DeltaNetCfg 0 = none := by
  decide

/-- 65 tokens is past `maxChunkTokens = 64`. -/
theorem chunkOverMax_lower_none :
    lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 qwen4DeltaNetCfg 65 = none := by
  decide

/-- `qkv_z_ab` is 1 MB, under `64 * 24704`. -/
def lowerUndersizedQkvMutant : DeltaNetVtcmConfig :=
  { qwen4DeltaNetCfg with qkvScratchBytes := 1024 * 1024 }

theorem undersizedQkv_lower_none :
    lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 lowerUndersizedQkvMutant
      qwen4DeltaNetChunkTokens = none := by
  decide

private theorem qsaExtern_allowed :
    ∀ ext ∈ qsaExterns, ext ∈ cdspLeafExterns := by
  decide

private theorem qsaExtern_nodup : (qsaExterns.map (·.name)).Nodup := by
  decide

private def qsaAbi : List (String × LLVMType × List LLVMType) :=
  [ ("linfer_hvx_qsa_block4_flash", .void,
      [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0,
        .int .i32, .int .i32, .int .i32]) ]

private theorem qsaAbi_in_externs (name : String) (ret : LLVMType) (params : List LLVMType)
    (h : (name, ret, params) ∈ qsaAbi) :
    ∃ ext ∈ qsaExterns, ext.name = name ∧ ext.retTy = ret ∧ ext.paramTys = params := by
  simp only [qsaAbi, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨rfl, rfl, rfl⟩
  exact ⟨cdspLeafExterns[6]!, by simp [qsaExterns], rfl, rfl, rfl⟩

private theorem qsa_call_allowed (m : LLVMModule) (hExt : m.externs = qsaExterns)
    (retTy : LLVMType) (name : String) (args : List (LLVMType × Operand))
    (hAbi : (name, retTy, args.map Prod.fst) ∈ qsaAbi) :
    AllowedCDSPInstr m (.call none retTy name args .ccc) := by
  obtain ⟨ext, hIn, hname, hret, hparams⟩ :=
    qsaAbi_in_externs name retTy (args.map Prod.fst) hAbi
  refine Or.inr ⟨ext, ?_, hname, hret, hparams⟩
  simpa [hExt] using hIn

theorem lowerQsaFlashModule_sound
    (target : TargetProfile) (cfg : QsaVtcmConfig)
    (batchTokens kvSeqLen activeBlockCount : Nat) (m : LLVMModule)
    (h : lowerQsaFlashModule target cfg batchTokens kvSeqLen activeBlockCount = some m) :
    FreestandingCDSPModuleSound target cdspLeafExterns m := by
  unfold lowerQsaFlashModule at h
  dsimp only at h
  split at h
  · cases h
  · injection h with hm
    subst hm
    refine ⟨rfl, rfl, rfl, qsaExtern_nodup, ?_, ?_⟩
    · intro ext hmem
      exact qsaExtern_allowed ext hmem
    · intro fn hFn blk hBlk ins hIns
      have hFn' : fn = qsaFlashFn cfg batchTokens kvSeqLen activeBlockCount := by
        simpa [List.mem_singleton] using hFn
      subst hFn'
      have hBlk' : blk ∈ (qsaFlashFn cfg batchTokens kvSeqLen activeBlockCount).blocks := hBlk
      simp only [qsaFlashFn, List.mem_singleton] at hBlk'
      subst hBlk'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hIns
      rcases hIns with rfl | rfl | rfl | rfl | rfl
      · trivial
      · trivial
      · trivial
      · trivial
      · exact qsa_call_allowed _ rfl _ _ _ (by simp [qsaAbi])

/-- `qwen4QsaCfg` lowers a 64-token tile over 128 active blocks. The host, not this module,
    validates the block list and the MTP mask. -/
theorem qwen4QsaLower_nonvacuous :
    ∃ m, lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
        qwen4QsaBatchTokens qwen4QsaKvSeqLen qwen4QsaActiveBlocks = some m ∧
      FreestandingCDSPModuleSound TargetProfile.sm8750HexagonV79 cdspLeafExterns m := by
  cases hLow : lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
      qwen4QsaBatchTokens qwen4QsaKvSeqLen qwen4QsaActiveBlocks with
  | none =>
    exfalso
    revert hLow
    decide
  | some m =>
    exact ⟨m, rfl, lowerQsaFlashModule_sound _ _ _ _ _ _ hLow⟩

/-- `kv_new` starts inside `q_and_gate`. -/
def lowerOverlappingQsaMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with kvNewBase := 512 * 1024 }

theorem overlappingQsa_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 lowerOverlappingQsaMutant
      qwen4QsaBatchTokens qwen4QsaKvSeqLen qwen4QsaActiveBlocks = none := by
  decide

/-- A zero-length query tile is not a schedule. -/
theorem zeroBatchQsa_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
      0 qwen4QsaKvSeqLen qwen4QsaActiveBlocks = none := by
  decide

/-- 129 active blocks is past `maxActiveBlocks = 128`. -/
theorem overActiveBlocks_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
      qwen4QsaBatchTokens qwen4QsaKvSeqLen 129 = none := by
  decide

/-- Scratch is 128 KiB, under `205312`. -/
def lowerUndersizedQsaScratchMutant : QsaVtcmConfig :=
  { qwen4QsaCfg with scratchBytes := 128 * 1024 }

theorem undersizedQsaScratch_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 lowerUndersizedQsaScratchMutant
      qwen4QsaBatchTokens qwen4QsaKvSeqLen qwen4QsaActiveBlocks = none := by
  decide

/-- `kvSeqLen + batchTokens` is past `maxKvSeqLen`. -/
theorem kvPlusBatchPastMax_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
      1 1048576 1 = none := by
  decide

/-- Zero active blocks is not a schedule. -/
theorem emptyActiveBlocks_lower_none :
    lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
      qwen4QsaBatchTokens qwen4QsaKvSeqLen 0 = none := by
  decide

end LeanInfer.Proofs
