import LeanInfer.Spec
import LeanInfer.Models.Qwen4

namespace LeanInfer.Proofs

open LeanInfer.IR
open LeanInfer.Planner
open LeanInfer.Spec

theorem planEngramPageRead_sound (hook : EngramHookSpec) (fileTotalBytes bufferAlign headIdx rowIdx : Nat)
    (req : DirectIoReadReq)
    (h : planEngramPageRead hook fileTotalBytes bufferAlign headIdx rowIdx = some req) :
    DirectIoReadSound hook fileTotalBytes req := by
  unfold planEngramPageRead at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  dsimp only at h
  split at h
  · simp at h
  split at h
  next h_first h_alignH h_rowmodH h_fitH h_boundsH h_totalH h_pageH =>
    have hg1 : hook.pageBytes = ufsDirectPageAlign ∧ 0 < hook.rowsPerPage ∧
        0 < hook.rowPackedBytes ∧ 0 < hook.slotAlignBytes ∧ 0 < bufferAlign := by
      have hf : (hook.pageBytes != ufsDirectPageAlign || hook.rowsPerPage == 0 ||
          hook.rowPackedBytes == 0 || hook.slotAlignBytes == 0 || bufferAlign == 0) = false := by
        cases hb : (hook.pageBytes != ufsDirectPageAlign || hook.rowsPerPage == 0 ||
            hook.rowPackedBytes == 0 || hook.slotAlignBytes == 0 || bufferAlign == 0) with
        | false => rfl
        | true => simp [hb] at h_first
      simp only [Bool.or_eq_false_iff, bne_eq_false_iff_eq, beq_eq_false_iff_ne, ne_eq] at hf
      obtain ⟨⟨⟨⟨hpb, hrp⟩, hrpb⟩, hsa⟩, hba⟩ := hf
      exact ⟨hpb, by omega, by omega, by omega, by omega⟩
    obtain ⟨h_page, h_rpp_pos, h_rpb_pos, h_sa_pos, h_ba_pos⟩ := hg1
    have h_align : bufferAlign % ufsDirectPageAlign = 0 := by
      simpa using h_alignH
    have h_rowmod : hook.rowPackedBytes % hook.slotAlignBytes = 0 := by
      simpa using h_rowmodH
    have h_meta_fit :
        hook.rowsPerPage * (hook.rowPackedBytes + hook.scaleBytesPerRow) + hook.headerBytes
          ≤ hook.pageBytes := by
      omega
    have h_payload_le_page : hook.rowsPerPage * hook.rowPackedBytes ≤ hook.pageBytes := by
      have hmul : hook.rowsPerPage * hook.rowPackedBytes ≤
          hook.rowsPerPage * (hook.rowPackedBytes + hook.scaleBytesPerRow) :=
        Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
      omega
    have h_total : (hook.numRows + hook.rowsPerPage - 1) / hook.rowsPerPage * hook.pageBytes
        ≤ fileTotalBytes := by omega
    have hb_false : (decide (headIdx ≥ hook.numHashHeads) || decide (rowIdx ≥ hook.numRows)) = false := by
      cases hbd : (decide (headIdx ≥ hook.numHashHeads) || decide (rowIdx ≥ hook.numRows)) with
      | false => rfl
      | true => simp [hbd] at h_boundsH
    have h_head : headIdx < hook.numHashHeads := by
      have hbf := hb_false
      simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not] at hbf
      omega
    have h_row : rowIdx < hook.numRows := by
      have hbf := hb_false
      simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not] at hbf
      omega
    have h_inj : DirectIoReadReq.mk headIdx rowIdx bufferAlign
        (rowIdx / hook.rowsPerPage * hook.pageBytes) hook.pageBytes
        (rowIdx % hook.rowsPerPage) (rowIdx % hook.rowsPerPage * hook.rowPackedBytes)
        hook.rowPackedBytes = req := Option.some.inj h
    subst h_inj
    have h_slotmod : (rowIdx % hook.rowsPerPage * hook.rowPackedBytes) % hook.slotAlignBytes = 0 := by
      have hdvd : hook.slotAlignBytes ∣ hook.rowPackedBytes :=
        (Nat.dvd_iff_mod_eq_zero).mpr h_rowmod
      exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hdvd (Nat.dvd_mul_left _ _))
    have h_mod_lt : rowIdx % hook.rowsPerPage < hook.rowsPerPage := Nat.mod_lt _ h_rpp_pos
    have h_slot_payload :
        rowIdx % hook.rowsPerPage * hook.rowPackedBytes + hook.rowPackedBytes
          ≤ hook.rowsPerPage * hook.rowPackedBytes := by
      have h1 : (rowIdx % hook.rowsPerPage + 1) ≤ hook.rowsPerPage := by omega
      have h2 : (rowIdx % hook.rowsPerPage + 1) * hook.rowPackedBytes
          ≤ hook.rowsPerPage * hook.rowPackedBytes :=
        Nat.mul_le_mul_right _ h1
      have h3 : (rowIdx % hook.rowsPerPage + 1) * hook.rowPackedBytes
          = rowIdx % hook.rowsPerPage * hook.rowPackedBytes + hook.rowPackedBytes := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
    have h_pagealign : (rowIdx / hook.rowsPerPage * hook.pageBytes) % ufsDirectPageAlign = 0 := by
      have heq : rowIdx / hook.rowsPerPage * hook.pageBytes
          = rowIdx / hook.rowsPerPage * ufsDirectPageAlign := by rw [h_page]
      rw [heq]
      exact Nat.mul_mod_left _ _
    refine ⟨h_page, h_rpp_pos, h_rpb_pos, h_sa_pos, h_meta_fit, h_head, h_row, h_ba_pos, h_align,
      h_pagealign, h_page, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_⟩
    · exact h_slotmod
    · exact h_slot_payload
    · exact Nat.le_trans h_slot_payload h_payload_le_page
    · exact h_total
    · exact h_pageH
  · simp at h

theorem qwen4EngramSample_nonvacuous :
    ∃ req, planEngramPageRead LeanInfer.Models.qwen4Engram20B
        LeanInfer.Models.qwen4EngramFileBytes 4096 0 42 = some req ∧
      DirectIoReadSound LeanInfer.Models.qwen4Engram20B
        LeanInfer.Models.qwen4EngramFileBytes req := by
  cases hplan : planEngramPageRead LeanInfer.Models.qwen4Engram20B
      LeanInfer.Models.qwen4EngramFileBytes 4096 0 42 with
  | none =>
    exfalso
    unfold planEngramPageRead at hplan
    simp [LeanInfer.Models.qwen4Engram20B, LeanInfer.Models.qwen4EngramFileBytes,
      ufsDirectPageAlign] at hplan
  | some req =>
    exact ⟨req, rfl, planEngramPageRead_sound _ _ _ _ _ _ hplan⟩

/-- A successful read may be short. Its exact suffix must fit the file, and
    the next direct request may start only if that suffix remains aligned. -/
theorem expertRead_progress (file bankStart bankSize off len dst done got : Nat)
    (hbank : bankStart ≤ file) (hsize : bankSize ≤ file - bankStart)
    (hoff : off ≤ bankSize) (hlen : len ≤ bankSize - off)
    (hpos : (bankStart + off) % 4096 = 0) (hdst : dst % 4096 = 0)
    (halign : len % 4096 = 0)
    (hread : 0 < got ∧ got ≤ min (len - done) 4194304) :
    let cursor := done + got
    let remaining := len - cursor
    remaining < len - done ∧
    cursor + remaining = len ∧
    bankStart + off + cursor + remaining ≤ file ∧
    (remaining % 4096 = 0 →
      (bankStart + off + cursor) % 4096 = 0 ∧ (dst + cursor) % 4096 = 0) := by
  dsimp only
  omega

open LeanInfer.Models

/-- At production width neither layer discovery nor a different router count
    can select an absent or miniature Engram hook. -/
theorem qwen4ProductionEngram_required (layers vocab experts : Nat) (anchor : Option Nat)
    (hook : Option EngramHookSpec)
    (h : qwen4EngramHookFor layers 2048 vocab experts anchor = .ok hook) :
    anchor = some 1 ∧ hook = some qwen4Engram20B := by
  by_cases ha : anchor = some 1
  · subst anchor
    simp [qwen4EngramHookFor, qwen4Engram20B] at h ⊢
    exact h.symm
  · simp [qwen4EngramHookFor, qwen4Engram20B, ha] at h

/-- The production shard open check succeeds exactly at and above the final
    page boundary, including the partially populated last page. -/
theorem qwen4ProductionEngram_coverage (bytes : Nat) :
    (planEngramPageRead qwen4Engram20B bytes 4096 0 0).isSome = true ↔
      qwen4EngramFileBytes ≤ bytes := by
  simp [planEngramPageRead, qwen4EngramFileBytes, qwen4Engram20B, ufsDirectPageAlign]
  split <;> simp_all <;> omega

end LeanInfer.Proofs
