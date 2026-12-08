import LeanInfer.Spec
import LeanInfer.Hexagon.Lower

namespace LeanInfer.Proofs

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec
open LeanInfer.Hexagon
open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

private theorem contains_eq_true_iff_mem {α : Type} [DecidableEq α] (l : List α) (x : α) :
    l.contains x = true ↔ x ∈ l := by
  simp

private theorem contains_eq_false_iff_not_mem {α : Type} [DecidableEq α] (l : List α) (x : α) :
    l.contains x = false ↔ x ∉ l := by
  rw [← Bool.not_eq_true, contains_eq_true_iff_mem]

private theorem isAllowedCDSPInstr_iff
    (m : LLVMModule) (allowed : List LLVMExtern) (ins : LLVMInstr) :
    isAllowedCDSPInstr m allowed ins = true ↔ AllowedCDSPInstr m allowed ins := by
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
    (m : LLVMModule) (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m cdspLeafExterns (.call none .void "linfer_hvx_rmsnorm_fwht" args .ccc) := by
  right
  refine ⟨cdspLeafExterns[0]!, ?_, rfl, rfl, hArgs.symm⟩
  decide

private theorem allowed_call_hmx_gemm_qtile
    (m : LLVMModule) (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m cdspLeafExterns (.call none .void "linfer_hmx_gemm_qtile" args .ccc) := by
  right
  refine ⟨cdspLeafExterns[1]!, ?_, rfl, rfl, hArgs.symm⟩
  decide

private theorem allowed_call_vtcm_dma_transfer
    (m : LLVMModule) (args : List (LLVMType × Operand))
    (hArgs : args.map Prod.fst = [.ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32]) :
    AllowedCDSPInstr m cdspLeafExterns (.call none .void "linfer_vtcm_dma_transfer" args .ccc) := by
  right
  refine ⟨cdspLeafExterns[7]!, ?_, rfl, rfl, hArgs.symm⟩
  decide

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
          · exact allowed_call_rmsnorm_fwht _ _ rfl
          · exact allowed_call_vtcm_dma_transfer _ _ rfl
        · rw [List.mem_flatMap] at hStep
          rcases hStep with ⟨⟨stepIdx, activeSlot, waitCh, prefetchSlot?, prefetchChannel?,
            computeReadSlice, dmaWriteSlice⟩, _, hStepIns⟩
          cases prefetchSlot? with
          | none =>
            rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
            · exact allowed_call_vtcm_dma_transfer _ _ rfl
            · exact allowed_call_hmx_gemm_qtile _ _ rfl
          | some nextSlot =>
            cases prefetchChannel? with
            | none =>
              rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
              · exact allowed_call_vtcm_dma_transfer _ _ rfl
              · exact allowed_call_hmx_gemm_qtile _ _ rfl
            | some nextCh =>
              rcases mem_pair_of_eq (a := _) (b := _) rfl hStepIns with rfl | rfl
              · exact allowed_call_vtcm_dma_transfer _ _ rfl
              · exact allowed_call_hmx_gemm_qtile _ _ rfl

end LeanInfer.Proofs
