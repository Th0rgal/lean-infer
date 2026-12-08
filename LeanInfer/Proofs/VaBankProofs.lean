import LeanInfer.Spec
import LeanInfer.Models.Qwen4

/-!
# `LeanInfer.Proofs.VaBankProofs` — soundness & non-vacuity of the compile-time VA bank partitioner

Main results:
- `planVaBanks_sound`: every plan returned by `planVaBanks` satisfies `VaBankPlanSound` (including
  4096 B `hostFileOffset` alignment and pairwise `BanksDisjointInFile`).
- `planVaBanks_sample_nonvacuous`: existential non-vacuity witness on a realistic multi-bank Qwen4
  weight descriptor sample (`> 1.92 GiB` triggering multi-bank split).
-/

namespace LeanInfer.Proofs

open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec

namespace VaBank

/-- Verbatim copy of the private `finalizeBank`. -/
def finalizeModel
    (pageAlign maxPinned bankId firstLayer lastLayer rawUsed hostOff pinnedSoFar : Nat) :
    VaBank × Nat :=
  let total := alignUp rawUsed pageAlign
  if pinnedSoFar + total ≤ maxPinned then
    ({ bankId         := bankId
       firstLayer     := firstLayer
       lastLayer      := lastLayer
       hostFileOffset := hostOff
       totalBytes     := total
       residency      := .pinnedRpcmem }, pinnedSoFar + total)
  else
    ({ bankId         := bankId
       firstLayer     := firstLayer
       lastLayer      := lastLayer
       hostFileOffset := hostOff
       totalBytes     := total
       residency      := .pagedOdirectRing }, pinnedSoFar)

abbrev PackRes := Option (List VaBank × List TensorBankBinding × Nat)

abbrev PackRec :=
  Nat → Nat → Nat → Nat → Nat → Nat → List TensorBankBinding → List VaBank → PackRes

def packNil (pageAlign effBankCap maxPinned : Nat)
    (curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar : Nat)
    (accBindings : List TensorBankBinding) (accBanks : List VaBank) : PackRes :=
  if curOff == 0 then
    some (accBanks.reverse, accBindings.reverse, pinnedSoFar)
  else
    let (lastBank, pinnedFinal) :=
      finalizeModel pageAlign maxPinned curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar
    if lastBank.totalBytes > effBankCap then
      none
    else
      some ((lastBank :: accBanks).reverse, accBindings.reverse, pinnedFinal)

def packStep (tileAlign pageAlign effBankCap maxPinned : Nat) (rec : PackRec)
    (curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar : Nat)
    (accBindings : List TensorBankBinding) (accBanks : List VaBank)
    (t : WeightTensorDesc) : PackRes :=
  if t.byteLen == 0 || alignUp t.byteLen pageAlign > effBankCap then
    none
  else if curOff == 0 then
    let bind : TensorBankBinding := {
      tensorName := t.name
      layerIdx   := t.layerIdx
      bankId     := curBankId
      offset     := 0
      byteLen    := t.byteLen
    }
    rec curBankId t.layerIdx t.layerIdx t.byteLen hostOff pinnedSoFar
      (bind :: accBindings) accBanks
  else
    let alignedOff := alignUp curOff tileAlign
    let candEndAligned := alignUp (alignedOff + t.byteLen) pageAlign
    let curAligned := alignUp curOff pageAlign
    let wouldSpillPinnedBudget :=
      pinnedSoFar + curAligned ≤ maxPinned &&
      pinnedSoFar + candEndAligned > maxPinned
    if candEndAligned ≤ effBankCap && !wouldSpillPinnedBudget then
      let bind : TensorBankBinding := {
        tensorName := t.name
        layerIdx   := t.layerIdx
        bankId     := curBankId
        offset     := alignedOff
        byteLen    := t.byteLen
      }
      let nextLast := Nat.max curLastLayer t.layerIdx
      rec curBankId curFirstLayer nextLast (alignedOff + t.byteLen) hostOff pinnedSoFar
        (bind :: accBindings) accBanks
    else
      let (closedBank, pinnedNext) :=
        finalizeModel pageAlign maxPinned curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar
      if closedBank.totalBytes > effBankCap then
        none
      else
        let nextBankId := curBankId + 1
        let nextHostOff := hostOff + closedBank.totalBytes
        let bind : TensorBankBinding := {
          tensorName := t.name
          layerIdx   := t.layerIdx
          bankId     := nextBankId
          offset     := 0
          byteLen    := t.byteLen
        }
        rec nextBankId t.layerIdx t.layerIdx t.byteLen nextHostOff pinnedNext
          (bind :: accBindings) (closedBank :: accBanks)

def packModel (tileAlign pageAlign effBankCap maxPinned : Nat) :
    List WeightTensorDesc → PackRec
  | [] => packNil pageAlign effBankCap maxPinned
  | t :: rest => fun curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar accBindings accBanks =>
    packStep tileAlign pageAlign effBankCap maxPinned (packModel tileAlign pageAlign effBankCap maxPinned rest)
      curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar accBindings accBanks t

theorem packModel_unique (tileAlign pageAlign effBankCap maxPinned : Nat)
    (f : Nat → Nat → Nat → Nat → Nat → Nat → List TensorBankBinding → List VaBank →
      List WeightTensorDesc → PackRes)
    (hnil : ∀ a b c d e g bs ks, f a b c d e g bs ks [] =
      packNil pageAlign effBankCap maxPinned a b c d e g bs ks)
    (hcons : ∀ a b c d e g bs ks t rest, f a b c d e g bs ks (t :: rest) =
      packStep tileAlign pageAlign effBankCap maxPinned (fun a b c d e g bs ks => f a b c d e g bs ks rest)
        a b c d e g bs ks t) :
    ∀ l a b c d e g bs ks, f a b c d e g bs ks l =
      packModel tileAlign pageAlign effBankCap maxPinned l a b c d e g bs ks := by
  intro l
  induction l with
  | nil => intro a b c d e g bs ks; exact hnil a b c d e g bs ks
  | cons t rest ih =>
    intro a b c d e g bs ks
    rw [hcons]
    have hfun : (fun a b c d e g bs ks => f a b c d e g bs ks rest) =
        packModel tileAlign pageAlign effBankCap maxPinned rest := by
      funext a b c d e g bs ks; exact ih a b c d e g bs ks
    rw [hfun]
    rfl

theorem packModel_of_eq (tileAlign pageAlign effBankCap maxPinned : Nat)
    (f : Nat → Nat → Nat → Nat → Nat → Nat → List TensorBankBinding → List VaBank →
      List WeightTensorDesc → PackRes)
    (a b c d e g : Nat) (bs : List TensorBankBinding) (ks : List VaBank)
    (l : List WeightTensorDesc) (r : List VaBank × List TensorBankBinding × Nat)
    (h : f a b c d e g bs ks l = some r)
    (hnil : ∀ a b c d e g bs ks, f a b c d e g bs ks [] =
      packNil pageAlign effBankCap maxPinned a b c d e g bs ks)
    (hcons : ∀ a b c d e g bs ks t rest, f a b c d e g bs ks (t :: rest) =
      packStep tileAlign pageAlign effBankCap maxPinned (fun a b c d e g bs ks => f a b c d e g bs ks rest)
        a b c d e g bs ks t) :
    packModel tileAlign pageAlign effBankCap maxPinned l a b c d e g bs ks = some r := by
  rw [← packModel_unique tileAlign pageAlign effBankCap maxPinned f hnil hcons]
  exact h

theorem alignUp_of_pos {x a : Nat} (ha : 0 < a) : alignUp x a = ((x + a - 1) / a) * a := by
  unfold alignUp
  have : (a == 0) = false := by simp; omega
  simp [this]

theorem alignUp_mod {x a : Nat} (ha : 0 < a) : alignUp x a % a = 0 := by
  rw [alignUp_of_pos ha]; exact Nat.mul_mod_left _ _

theorem le_alignUp {x a : Nat} (ha : 0 < a) : x ≤ alignUp x a := by
  rw [alignUp_of_pos ha]
  have h1 := Nat.div_add_mod (x + a - 1) a
  have h2 := Nat.mod_lt (x + a - 1) ha
  rw [Nat.mul_comm] at h1
  omega

theorem alignUp_pos {x a : Nat} (ha : 0 < a) (hx : 0 < x) : 0 < alignUp x a :=
  Nat.lt_of_lt_of_le hx (le_alignUp ha)

private theorem add_mod_zero {a b m : Nat} (ha : a % m = 0) (hb : b % m = 0) :
    (a + b) % m = 0 := by
  rw [Nat.add_mod, ha, hb]; simp

theorem sumPinned_append_single (l : List VaBank) (b : VaBank) :
    sumPinnedBankBytes (l ++ [b]) = sumPinnedBankBytes l +
      (match b.residency with
       | .pinnedRpcmem => b.totalBytes
       | .pagedOdirectRing => 0) := by
  unfold sumPinnedBankBytes
  rw [List.foldl_append]
  obtain ⟨_, _, _, _, _, r⟩ := b
  cases r <;> simp

theorem finalizeModel_spec (pageAlign maxPinned bankId firstLayer lastLayer rawUsed hostOff pinned : Nat)
    (banks : List VaBank) (hp : pinned = sumPinnedBankBytes banks.reverse) (hle : pinned ≤ maxPinned) :
    let r := finalizeModel pageAlign maxPinned bankId firstLayer lastLayer rawUsed hostOff pinned
    r.1.bankId = bankId ∧ r.1.hostFileOffset = hostOff ∧ r.1.totalBytes = alignUp rawUsed pageAlign ∧
    r.2 = sumPinnedBankBytes (r.1 :: banks).reverse ∧ r.2 ≤ maxPinned := by
  simp only [finalizeModel]
  split
  · refine ⟨rfl, rfl, rfl, ?_, by assumption⟩
    rw [List.reverse_cons, sumPinned_append_single, ← hp]
  · refine ⟨rfl, rfl, rfl, ?_, hle⟩
    rw [List.reverse_cons, sumPinned_append_single, ← hp]
    simp

/-- Loop invariant of the packing loop (including `hostFileOffset` alignment and file disjointness). -/
def Inv (tileAlign pageAlign effBankCap maxPinned : Nat)
    (curBankId curOff hostOff pinnedSoFar : Nat)
    (accBindings : List TensorBankBinding) (accBanks : List VaBank) : Prop :=
  0 < tileAlign ∧ 0 < pageAlign ∧
  hostOff % pageAlign = 0 ∧
  (∀ bk ∈ accBanks, bk.bankId < curBankId ∧ 0 < bk.totalBytes ∧
     bk.hostFileOffset % pageAlign = 0 ∧
     bk.totalBytes % pageAlign = 0 ∧ bk.totalBytes ≤ effBankCap ∧
     bk.hostFileOffset + bk.totalBytes ≤ hostOff) ∧
  accBanks.Pairwise BanksDisjointInFile ∧
  (accBanks.map (·.bankId)).Nodup ∧
  pinnedSoFar = sumPinnedBankBytes accBanks.reverse ∧
  pinnedSoFar ≤ maxPinned ∧
  (∀ b ∈ accBindings, 0 < b.byteLen ∧ b.offset % tileAlign = 0 ∧
     ((b.bankId = curBankId ∧ b.offset + b.byteLen ≤ curOff) ∨
      (∃ bk ∈ accBanks, bk.bankId = b.bankId ∧ b.offset + b.byteLen ≤ bk.totalBytes))) ∧
  accBindings.Pairwise BindingsDisjointInBank

/-- Post-condition of the packing loop. -/
def Post (tileAlign pageAlign effBankCap maxPinned : Nat)
    (banks : List VaBank) (bindings : List TensorBankBinding) (pinned : Nat) : Prop :=
  (banks.map (·.bankId)).Nodup ∧
  banks.Pairwise BanksDisjointInFile ∧
  pinned = sumPinnedBankBytes banks ∧
  pinned ≤ maxPinned ∧
  (∀ bank ∈ banks, 0 < bank.totalBytes ∧ bank.hostFileOffset % pageAlign = 0 ∧
     bank.totalBytes % pageAlign = 0 ∧ bank.totalBytes ≤ effBankCap) ∧
  bindings.Pairwise BindingsDisjointInBank ∧
  (∀ bind ∈ bindings, 0 < bind.byteLen ∧ bind.offset % tileAlign = 0 ∧
     ∃ bank ∈ banks, bank.bankId = bind.bankId ∧ bind.offset + bind.byteLen ≤ bank.totalBytes)

theorem banksDisjointInFile_symm {a b : VaBank}
    (h : BanksDisjointInFile a b) : BanksDisjointInFile b a := by
  rcases h with h1 | h1
  · exact Or.inr h1
  · exact Or.inl h1

theorem pairwise_reverse_banks {l : List VaBank}
    (h : l.Pairwise BanksDisjointInFile) : l.reverse.Pairwise BanksDisjointInFile := by
  rw [List.pairwise_reverse]
  exact h.imp banksDisjointInFile_symm

theorem bindingsDisjointInBank_symm {a b : TensorBankBinding}
    (h : BindingsDisjointInBank a b) : BindingsDisjointInBank b a := by
  intro he
  rcases h he.symm with h1 | h1
  · exact Or.inr h1
  · exact Or.inl h1

theorem pairwise_reverse_disjoint {l : List TensorBankBinding}
    (h : l.Pairwise BindingsDisjointInBank) : l.reverse.Pairwise BindingsDisjointInBank := by
  rw [List.pairwise_reverse]
  exact h.imp bindingsDisjointInBank_symm

theorem post_of_closed {tileAlign pageAlign effBankCap maxPinned bid off host pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off host pinned binds banks)
    (hclosed : ∀ b ∈ binds,
      ∃ bk ∈ banks, bk.bankId = b.bankId ∧ b.offset + b.byteLen ≤ bk.totalBytes) :
    Post tileAlign pageAlign effBankCap maxPinned banks.reverse binds.reverse pinned := by
  obtain ⟨_, _, _, hbk, hbpw, hnd, hp, hle, hb, hpw⟩ := hinv
  refine ⟨?_, pairwise_reverse_banks hbpw, hp, hle, ?_, pairwise_reverse_disjoint hpw, ?_⟩
  · rw [List.map_reverse]; exact (List.reverse_perm _).nodup_iff.mpr hnd
  · intro bank hm
    obtain ⟨_, h2, h3, h4, h5, _⟩ := hbk bank (List.mem_reverse.mp hm)
    exact ⟨h2, h3, h4, h5⟩
  · intro bind hm
    have hm' := List.mem_reverse.mp hm
    obtain ⟨h1, h2, _⟩ := hb bind hm'
    obtain ⟨bk, hbkm, hid, hfit⟩ := hclosed bind hm'
    exact ⟨h1, h2, bk, List.mem_reverse.mpr hbkm, hid, hfit⟩

theorem inv_close {tileAlign pageAlign effBankCap maxPinned bid off host pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank} {bk : VaBank} {pinned' : Nat}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off host pinned binds banks)
    (hoff : 0 < off)
    (hid : bk.bankId = bid) (hhost : bk.hostFileOffset = host)
    (htot : bk.totalBytes = alignUp off pageAlign)
    (hp' : pinned' = sumPinnedBankBytes (bk :: banks).reverse) (hle' : pinned' ≤ maxPinned)
    (hcap : bk.totalBytes ≤ effBankCap) :
    Inv tileAlign pageAlign effBankCap maxPinned (bid + 1) 0 (host + bk.totalBytes) pinned' binds (bk :: banks) ∧
    ∀ b ∈ binds, ∃ k ∈ bk :: banks, k.bankId = b.bankId ∧ b.offset + b.byteLen ≤ k.totalBytes := by
  obtain ⟨ht, hpa, hhostMod, hbk, hbpw, hnd, _, _, hb, hpw⟩ := hinv
  have hbkMod : bk.totalBytes % pageAlign = 0 := by
    rw [htot]; exact alignUp_mod hpa
  have hclosed : ∀ b ∈ binds,
      ∃ k ∈ bk :: banks, k.bankId = b.bankId ∧ b.offset + b.byteLen ≤ k.totalBytes := by
    intro b hm
    obtain ⟨_, _, h3⟩ := hb b hm
    rcases h3 with ⟨h3a, h3b⟩ | ⟨k, hk, hkid, hkfit⟩
    · refine ⟨bk, List.mem_cons_self .., by rw [hid, h3a], ?_⟩
      rw [htot]; exact Nat.le_trans h3b (le_alignUp hpa)
    · exact ⟨k, List.mem_cons_of_mem _ hk, hkid, hkfit⟩
  refine ⟨⟨ht, hpa, add_mod_zero hhostMod hbkMod, ?_, ?_, ?_, hp', hle', ?_, hpw⟩, hclosed⟩
  · intro k hk
    rcases List.mem_cons.mp hk with rfl | hk
    · refine ⟨by omega, ?_, ?_, hbkMod, hcap, ?_⟩
      · rw [htot]; exact alignUp_pos hpa hoff
      · rw [hhost]; exact hhostMod
      · rw [hhost]; exact Nat.le_refl _
    · obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hbk k hk
      exact ⟨by omega, h2, h3, h4, h5, by omega⟩
  · refine List.Pairwise.cons ?_ hbpw
    intro k hk
    obtain ⟨_, _, _, _, _, h6⟩ := hbk k hk
    exact Or.inr (by rw [hhost]; exact h6)
  · rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, hnd⟩
    intro hm
    obtain ⟨k, hk, hkid⟩ := List.mem_map.mp hm
    have := (hbk k hk).1
    omega
  · intro b hm
    obtain ⟨h1, h2, _⟩ := hb b hm
    exact ⟨h1, h2, Or.inr (hclosed b hm)⟩

theorem inv_bankId_le {tileAlign pageAlign effBankCap maxPinned bid off host pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off host pinned binds banks) :
    ∀ b ∈ binds, b.bankId ≤ bid := by
  obtain ⟨_, _, _, hbk, _, _, _, _, hb, _⟩ := hinv
  intro b hm
  obtain ⟨_, _, h3⟩ := hb b hm
  rcases h3 with ⟨h3a, _⟩ | ⟨k, hk, hkid, _⟩
  · omega
  · have := (hbk k hk).1; omega

theorem inv_fresh {tileAlign pageAlign effBankCap maxPinned bid host pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank} (nb : TensorBankBinding)
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid 0 host pinned binds banks)
    (hfresh : ∀ b ∈ binds, b.bankId < bid)
    (hnb : nb.bankId = bid) (hoff : nb.offset = 0) (hlen : 0 < nb.byteLen) :
    Inv tileAlign pageAlign effBankCap maxPinned bid nb.byteLen host pinned (nb :: binds) banks := by
  obtain ⟨ht, hpa, hhostMod, hbk, hbpw, hnd, hp, hle, hb, hpw⟩ := hinv
  refine ⟨ht, hpa, hhostMod, hbk, hbpw, hnd, hp, hle, ?_, ?_⟩
  · intro b hm
    rcases List.mem_cons.mp hm with rfl | hm
    · exact ⟨hlen, by rw [hoff]; exact Nat.zero_mod _, Or.inl ⟨hnb, by omega⟩⟩
    · obtain ⟨h1, h2, h3⟩ := hb b hm
      refine ⟨h1, h2, ?_⟩
      rcases h3 with ⟨h3a, _⟩ | h3
      · have := hfresh b hm; omega
      · exact Or.inr h3
  · refine List.Pairwise.cons ?_ hpw
    intro b hm heq
    have := hfresh b hm
    omega

theorem packModel_post (tileAlign pageAlign effBankCap maxPinned : Nat) :
    ∀ (l : List WeightTensorDesc) (bid fl ll off host pinned : Nat)
      (binds : List TensorBankBinding) (banks : List VaBank)
      (rBanks : List VaBank) (rBinds : List TensorBankBinding) (rPinned : Nat),
    Inv tileAlign pageAlign effBankCap maxPinned bid off host pinned binds banks →
    packModel tileAlign pageAlign effBankCap maxPinned l bid fl ll off host pinned binds banks =
      some (rBanks, rBinds, rPinned) →
    Post tileAlign pageAlign effBankCap maxPinned rBanks rBinds rPinned ∧
    rBinds.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) =
      binds.reverse.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) ++
        l.map (fun d => (d.name, d.layerIdx, d.byteLen)) := by
  intro l
  induction l with
  | nil =>
    intro bid fl ll off host pinned binds banks rBanks rBinds rPinned hinv h
    simp only [packModel, packNil] at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      have hoff : off = 0 := by simpa using (by assumption : (off == 0) = true)
      subst hoff
      refine ⟨post_of_closed hinv ?_, by simp⟩
      intro b hm
      obtain ⟨_, _, _, _, _, _, _, _, hb, _⟩ := hinv
      obtain ⟨h1, _, h3⟩ := hb b hm
      rcases h3 with ⟨_, h3⟩ | h3
      · omega
      · exact h3
    · have hoff : 0 < off := by
        have : ¬ off = 0 := by simpa using (by assumption : ¬ (off == 0) = true)
        omega
      obtain ⟨hid, hhost, htot, hp', hle'⟩ :=
        finalizeModel_spec pageAlign maxPinned bid fl ll off host pinned banks
          hinv.2.2.2.2.2.2.1 hinv.2.2.2.2.2.2.2.1
      revert h hid hhost htot hp' hle'
      generalize finalizeModel pageAlign maxPinned bid fl ll off host pinned = r
      obtain ⟨bk, p'⟩ := r
      intro h hid hhost htot hp' hle'
      simp only at h hid hhost htot hp' hle'
      split at h
      · exact absurd h (by simp)
      · rename_i hcap
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        obtain ⟨hinv', hclosed⟩ :=
          inv_close hinv hoff hid hhost htot hp' hle' (Nat.le_of_not_gt hcap)
        exact ⟨post_of_closed hinv' hclosed, by simp⟩
  | cons t rest ih =>
    intro bid fl ll off host pinned binds banks rBanks rBinds rPinned hinv h
    have ht := hinv.1
    have hpa := hinv.2.1
    simp only [packModel, packStep] at h
    split at h
    · exact absurd h (by simp)
    · rename_i hguard
      have hlen : 0 < t.byteLen := by
        have : ¬ t.byteLen = 0 := fun h0 => hguard (by simp [h0])
        omega
      have hproj : ∀ nb : TensorBankBinding, nb.tensorName = t.name → nb.layerIdx = t.layerIdx →
          nb.byteLen = t.byteLen →
          (nb :: binds).reverse.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) ++
            rest.map (fun d => (d.name, d.layerIdx, d.byteLen)) =
          binds.reverse.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) ++
            (t :: rest).map (fun d => (d.name, d.layerIdx, d.byteLen)) := by
        intro nb h1 h2 h3
        simp [h1, h2, h3]
      split at h
      · have hoff : off = 0 := by simpa using (by assumption : (off == 0) = true)
        subst hoff
        have hfresh : ∀ b ∈ binds, b.bankId < bid := by
          intro b hm
          obtain ⟨_, _, _, hbk, _, _, _, _, hb, _⟩ := hinv
          obtain ⟨h1, _, h3⟩ := hb b hm
          rcases h3 with ⟨_, h3⟩ | ⟨k, hk, hkid, _⟩
          · omega
          · have := (hbk k hk).1; omega
        have hinv' := inv_fresh ⟨t.name, t.layerIdx, bid, 0, t.byteLen⟩ hinv hfresh rfl rfl hlen
        obtain ⟨hpost, hmap⟩ := ih _ _ _ _ _ _ _ _ _ _ _ hinv' h
        exact ⟨hpost, hmap.trans (hproj _ rfl rfl rfl)⟩
      · have hoff : 0 < off := by
          have : ¬ off = 0 := by simpa using (by assumption : ¬ (off == 0) = true)
          omega
        split at h
        · obtain ⟨_, _, hhostMod, hbk, hbpw, hnd, hp, hle, hb, hpw⟩ := hinv
          have hge : off ≤ alignUp off tileAlign := le_alignUp ht
          have hinv' : Inv tileAlign pageAlign effBankCap maxPinned bid
              (alignUp off tileAlign + t.byteLen) host pinned
              ({ tensorName := t.name, layerIdx := t.layerIdx, bankId := bid,
                 offset := alignUp off tileAlign, byteLen := t.byteLen } :: binds) banks := by
            refine ⟨ht, hpa, hhostMod, hbk, hbpw, hnd, hp, hle, ?_, ?_⟩
            · intro b hm
              rcases List.mem_cons.mp hm with rfl | hm
              · exact ⟨hlen, alignUp_mod ht, Or.inl ⟨rfl, Nat.le_refl _⟩⟩
              · obtain ⟨h1, h2, h3⟩ := hb b hm
                refine ⟨h1, h2, ?_⟩
                rcases h3 with ⟨h3a, h3b⟩ | h3
                · exact Or.inl ⟨h3a, by omega⟩
                · exact Or.inr h3
            · refine List.Pairwise.cons ?_ hpw
              intro b hm heq
              obtain ⟨_, _, h3⟩ := hb b hm
              rcases h3 with ⟨_, h3b⟩ | ⟨k, hk, hkid, _⟩
              · exact Or.inr (by simp only; omega)
              · have := (hbk k hk).1
                simp only at heq
                omega
          obtain ⟨hpost, hmap⟩ := ih _ _ _ _ _ _ _ _ _ _ _ hinv' h
          exact ⟨hpost, hmap.trans (hproj _ rfl rfl rfl)⟩
        · obtain ⟨hid, hhost, htot, hp', hle'⟩ :=
            finalizeModel_spec pageAlign maxPinned bid fl ll off host pinned banks
              hinv.2.2.2.2.2.2.1 hinv.2.2.2.2.2.2.2.1
          revert h hid hhost htot hp' hle'
          generalize finalizeModel pageAlign maxPinned bid fl ll off host pinned = r
          obtain ⟨bk, p'⟩ := r
          intro h hid hhost htot hp' hle'
          simp only at h hid hhost htot hp' hle'
          split at h
          · exact absurd h (by simp)
          · rename_i hcap
            obtain ⟨hinvc, _⟩ :=
              inv_close hinv hoff hid hhost htot hp' hle' (Nat.le_of_not_gt hcap)
            have hfresh : ∀ b ∈ binds, b.bankId < bid + 1 := by
              intro b hm
              have := inv_bankId_le hinv b hm
              omega
            have hinv' := inv_fresh ⟨t.name, t.layerIdx, bid + 1, 0, t.byteLen⟩ hinvc hfresh rfl rfl hlen
            obtain ⟨hpost, hmap⟩ := ih _ _ _ _ _ _ _ _ _ _ _ hinv' h
            exact ⟨hpost, hmap.trans (hproj _ rfl rfl rfl)⟩

theorem packModel_post_init (tileAlign pageAlign effBankCap maxPinned : Nat)
    (ht : 0 < tileAlign) (hpa : 0 < pageAlign) (l : List WeightTensorDesc)
    (rBanks : List VaBank) (rBinds : List TensorBankBinding) (rPinned : Nat)
    (h : packModel tileAlign pageAlign effBankCap maxPinned l 0 0 0 0 0 0 [] [] =
      some (rBanks, rBinds, rPinned)) :
    Post tileAlign pageAlign effBankCap maxPinned rBanks rBinds rPinned ∧
    rBinds.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) =
      l.map (fun d => (d.name, d.layerIdx, d.byteLen)) := by
  have hinv : Inv tileAlign pageAlign effBankCap maxPinned 0 0 0 0 [] [] := by
    refine ⟨ht, hpa, Nat.zero_mod _, ?_, List.Pairwise.nil, ?_, ?_, Nat.zero_le _, ?_, List.Pairwise.nil⟩
    · intro bk hm; simp at hm
    · simp
    · rfl
    · intro b hm; simp at hm
  have := packModel_post tileAlign pageAlign effBankCap maxPinned l 0 0 0 0 0 0 [] []
    rBanks rBinds rPinned hinv h
  simpa using this

end VaBank

open VaBank in
/-- **Soundness of the VA bank partitioner**: every plan produced by `planVaBanks` satisfies
    the frozen `VaBankPlanSound` contract. -/
theorem planVaBanks_sound (target : TargetProfile) (tensors : List WeightTensorDesc)
    (plan : VaBankPlan) (h : planVaBanks target tensors = some plan) :
    VaBankPlanSound target tensors plan := by
  delta planVaBanks at h
  simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at h
  split at h
  · exact absurd h (by simp)
  · rename_i hguard
    have ht : 0 < target.tileAlignBytes := by
      have : ¬ target.tileAlignBytes = 0 := fun h0 => hguard (by simp [h0])
      omega
    have hpa : 0 < target.directIoPageBytes := by
      have : ¬ target.directIoPageBytes = 0 := fun h0 => hguard (by simp [h0])
      omega
    generalize hcapDef : (if target.pointerBits ≤ 32 then Nat.min target.vaWindowBytes 2147479552
      else target.vaWindowBytes) = effCap at h
    have hcapWin : effCap ≤ target.vaWindowBytes := by
      subst hcapDef; split
      · exact Nat.min_le_left _ _
      · exact Nat.le_refl _
    have hcap32 : target.pointerBits ≤ 32 → effCap ≤ 2147483647 := by
      intro hbits
      subst hcapDef
      split
      · exact Nat.le_trans (Nat.min_le_right _ _) (by decide)
      · contradiction
    split at h
    · exact absurd h (by simp)
    · split at h
      · exact absurd h (by simp)
      · rename_i banks bindings pinnedRaw hpack
        simp only [Option.some.injEq] at h
        subst h
        have hmodel := packModel_of_eq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hpack
          (by intros; rfl) (by intros; rfl)
        obtain ⟨⟨hnd, hbpw, hp, hle, hbk, hpw, hb⟩, hmap⟩ :=
          packModel_post_init _ _ _ _ ht hpa tensors banks bindings pinnedRaw hmodel
        refine ⟨ht, hpa, hmap, hnd, hbpw, rfl, rfl, hp ▸ hle, ?_, hpw, hb⟩
        intro bank hm
        obtain ⟨h1, h2, h3, h4⟩ := hbk bank hm
        exact ⟨h1, h2, h3, Nat.le_trans h4 hcapWin, fun hbits => Nat.le_trans h4 (hcap32 hbits)⟩

def sampleMultiBankTensors : List WeightTensorDesc :=
  [ { name := "blk.0.routed_exps", layerIdx := 0, byteLen := 1073741824 }
  , { name := "blk.1.routed_exps", layerIdx := 1, byteLen := 1073741824 } ]

/-- Kernel-checked existential non-vacuity witness: a 2 GiB two-layer tensor workload splits cleanly
    into 2 disjoint `< 2^31` VA banks on `sm8750HexagonV79` and satisfies `VaBankPlanSound`. -/
theorem planVaBanks_sample_nonvacuous :
    ∃ plan,
      planVaBanks TargetProfile.sm8750HexagonV79 sampleMultiBankTensors = some plan ∧
      VaBankPlanSound TargetProfile.sm8750HexagonV79 sampleMultiBankTensors plan ∧
      plan.banks.length = 2 := by
  cases h : planVaBanks TargetProfile.sm8750HexagonV79 sampleMultiBankTensors with
  | none =>
    exfalso
    revert h
    decide
  | some plan =>
    refine ⟨plan, rfl, planVaBanks_sound _ _ _ h, ?_⟩
    revert plan h
    decide

end LeanInfer.Proofs
