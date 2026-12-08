import LeanInfer.Spec

/-!
# `LeanInfer.Proofs.VaBankProofs` — soundness of the compile-time VA bank partitioner

Main result: `planVaBanks_sound`, i.e. every plan returned by `planVaBanks` satisfies
`LeanInfer.Spec.VaBankPlanSound`.

`packTensorsAux` / `finalizeBank` are `private` in `LeanInfer.Planner.VaBanks`, so they cannot be
named here.  We therefore restate the packing loop as `packStep` / `packModel` (a verbatim copy of
the body, with the recursive call abstracted as `rec`), prove the loop invariant on the model, and
transfer it to the real planner: after unfolding `planVaBanks`, the private function appears in the
goal and is unified against `packModel_unique`, whose equational premises are discharged by `rfl`
(kernel-checked definitional unfolding of the private function on `[]` / `t :: rest`).
-/

namespace LeanInfer.Proofs

open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Spec

namespace VaBank

/-! ## Model of the private packing loop -/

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

/-- Result type of the packing loop. -/
abbrev PackRes := Option (List VaBank × List TensorBankBinding × Nat)

/-- Type of the packing loop with the tensor list already fixed. -/
abbrev PackRec :=
  Nat → Nat → Nat → Nat → Nat → Nat → List TensorBankBinding → List VaBank → PackRes

/-- The `[]` branch of the private `packTensorsAux`. -/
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

/-- The `t :: rest` branch of the private `packTensorsAux`, recursive call abstracted as `rec`. -/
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

/-- Public model of the private `packTensorsAux`. -/
def packModel (tileAlign pageAlign effBankCap maxPinned : Nat) :
    List WeightTensorDesc → PackRec
  | [] => packNil pageAlign effBankCap maxPinned
  | t :: rest => fun curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar accBindings accBanks =>
    packStep tileAlign pageAlign effBankCap maxPinned (packModel tileAlign pageAlign effBankCap maxPinned rest)
      curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar accBindings accBanks t

/-- Any function obeying the `packTensorsAux` equations coincides with `packModel`. -/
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

/-- Transfer form of `packModel_unique`: the hypothesis `h` comes first so that `f` is fixed
    by unification before the equational premises are discharged. -/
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

/-! ## Arithmetic on `alignUp` -/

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

/-! ## Byte accounting -/

theorem sumPinned_append_single (l : List VaBank) (b : VaBank) :
    sumPinnedBankBytes (l ++ [b]) = sumPinnedBankBytes l +
      (match b.residency with
       | .pinnedRpcmem => b.totalBytes
       | .pagedOdirectRing => 0) := by
  unfold sumPinnedBankBytes
  rw [List.foldl_append]
  obtain ⟨_, _, _, _, _, r⟩ := b
  cases r <;> simp

/-- Specification of `finalizeModel`. -/
theorem finalizeModel_spec (pageAlign maxPinned bankId firstLayer lastLayer rawUsed hostOff pinned : Nat)
    (banks : List VaBank) (hp : pinned = sumPinnedBankBytes banks.reverse) (hle : pinned ≤ maxPinned) :
    let r := finalizeModel pageAlign maxPinned bankId firstLayer lastLayer rawUsed hostOff pinned
    r.1.bankId = bankId ∧ r.1.totalBytes = alignUp rawUsed pageAlign ∧
    r.2 = sumPinnedBankBytes (r.1 :: banks).reverse ∧ r.2 ≤ maxPinned := by
  simp only [finalizeModel]
  split
  · refine ⟨rfl, rfl, ?_, by assumption⟩
    rw [List.reverse_cons, sumPinned_append_single, ← hp]
  · refine ⟨rfl, rfl, ?_, hle⟩
    rw [List.reverse_cons, sumPinned_append_single, ← hp]
    simp

/-! ## Loop invariant -/

/-- Loop invariant of the packing loop. -/
def Inv (tileAlign pageAlign effBankCap maxPinned : Nat)
    (curBankId curOff pinnedSoFar : Nat)
    (accBindings : List TensorBankBinding) (accBanks : List VaBank) : Prop :=
  0 < tileAlign ∧ 0 < pageAlign ∧
  (∀ bk ∈ accBanks, bk.bankId < curBankId ∧ 0 < bk.totalBytes ∧
     bk.totalBytes % pageAlign = 0 ∧ bk.totalBytes ≤ effBankCap) ∧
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
  pinned = sumPinnedBankBytes banks ∧
  pinned ≤ maxPinned ∧
  (∀ bank ∈ banks, 0 < bank.totalBytes ∧ bank.totalBytes % pageAlign = 0 ∧
     bank.totalBytes ≤ effBankCap) ∧
  bindings.Pairwise BindingsDisjointInBank ∧
  (∀ bind ∈ bindings, 0 < bind.byteLen ∧ bind.offset % tileAlign = 0 ∧
     ∃ bank ∈ banks, bank.bankId = bind.bankId ∧ bind.offset + bind.byteLen ≤ bank.totalBytes)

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

/-- Finishing from an invariant state where every binding lives in a closed bank. -/
theorem post_of_closed {tileAlign pageAlign effBankCap maxPinned bid off pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off pinned binds banks)
    (hclosed : ∀ b ∈ binds,
      ∃ bk ∈ banks, bk.bankId = b.bankId ∧ b.offset + b.byteLen ≤ bk.totalBytes) :
    Post tileAlign pageAlign effBankCap maxPinned banks.reverse binds.reverse pinned := by
  obtain ⟨_, _, hbk, hnd, hp, hle, hb, hpw⟩ := hinv
  refine ⟨?_, hp, hle, ?_, pairwise_reverse_disjoint hpw, ?_⟩
  · rw [List.map_reverse]; exact (List.reverse_perm _).nodup_iff.mpr hnd
  · intro bank hm
    obtain ⟨_, h2, h3, h4⟩ := hbk bank (List.mem_reverse.mp hm)
    exact ⟨h2, h3, h4⟩
  · intro bind hm
    have hm' := List.mem_reverse.mp hm
    obtain ⟨h1, h2, _⟩ := hb bind hm'
    obtain ⟨bk, hbkm, hid, hfit⟩ := hclosed bind hm'
    exact ⟨h1, h2, bk, List.mem_reverse.mpr hbkm, hid, hfit⟩

/-- Closing the current bank preserves the invariant (with all bindings closed). -/
theorem inv_close {tileAlign pageAlign effBankCap maxPinned bid off pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank} {bk : VaBank} {pinned' : Nat}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off pinned binds banks)
    (hoff : 0 < off)
    (hid : bk.bankId = bid) (htot : bk.totalBytes = alignUp off pageAlign)
    (hp' : pinned' = sumPinnedBankBytes (bk :: banks).reverse) (hle' : pinned' ≤ maxPinned)
    (hcap : bk.totalBytes ≤ effBankCap) :
    Inv tileAlign pageAlign effBankCap maxPinned (bid + 1) 0 pinned' binds (bk :: banks) ∧
    ∀ b ∈ binds, ∃ k ∈ bk :: banks, k.bankId = b.bankId ∧ b.offset + b.byteLen ≤ k.totalBytes := by
  obtain ⟨ht, hpa, hbk, hnd, _, _, hb, hpw⟩ := hinv
  have hclosed : ∀ b ∈ binds,
      ∃ k ∈ bk :: banks, k.bankId = b.bankId ∧ b.offset + b.byteLen ≤ k.totalBytes := by
    intro b hm
    obtain ⟨_, _, h3⟩ := hb b hm
    rcases h3 with ⟨h3a, h3b⟩ | ⟨k, hk, hkid, hkfit⟩
    · refine ⟨bk, List.mem_cons_self .., by rw [hid, h3a], ?_⟩
      rw [htot]; exact Nat.le_trans h3b (le_alignUp hpa)
    · exact ⟨k, List.mem_cons_of_mem _ hk, hkid, hkfit⟩
  refine ⟨⟨ht, hpa, ?_, ?_, hp', hle', ?_, hpw⟩, hclosed⟩
  · intro k hk
    rcases List.mem_cons.mp hk with rfl | hk
    · refine ⟨by omega, ?_, ?_, hcap⟩
      · rw [htot]; exact alignUp_pos hpa hoff
      · rw [htot]; exact alignUp_mod hpa
    · obtain ⟨h1, h2, h3, h4⟩ := hbk k hk
      exact ⟨by omega, h2, h3, h4⟩
  · rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, hnd⟩
    intro hm
    obtain ⟨k, hk, hkid⟩ := List.mem_map.mp hm
    have := (hbk k hk).1
    omega
  · intro b hm
    obtain ⟨h1, h2, _⟩ := hb b hm
    exact ⟨h1, h2, Or.inr (hclosed b hm)⟩

/-- Every binding id is at most the current bank id. -/
theorem inv_bankId_le {tileAlign pageAlign effBankCap maxPinned bid off pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank}
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid off pinned binds banks) :
    ∀ b ∈ binds, b.bankId ≤ bid := by
  obtain ⟨_, _, hbk, _, _, _, hb, _⟩ := hinv
  intro b hm
  obtain ⟨_, _, h3⟩ := hb b hm
  rcases h3 with ⟨h3a, _⟩ | ⟨k, hk, hkid, _⟩
  · omega
  · have := (hbk k hk).1; omega

/-- Opening a fresh binding `[0, len)` in a bank strictly newer than all bindings. -/
theorem inv_fresh {tileAlign pageAlign effBankCap maxPinned bid pinned : Nat}
    {binds : List TensorBankBinding} {banks : List VaBank} (nb : TensorBankBinding)
    (hinv : Inv tileAlign pageAlign effBankCap maxPinned bid 0 pinned binds banks)
    (hfresh : ∀ b ∈ binds, b.bankId < bid)
    (hnb : nb.bankId = bid) (hoff : nb.offset = 0) (hlen : 0 < nb.byteLen) :
    Inv tileAlign pageAlign effBankCap maxPinned bid nb.byteLen pinned (nb :: binds) banks := by
  obtain ⟨ht, hpa, hbk, hnd, hp, hle, hb, hpw⟩ := hinv
  refine ⟨ht, hpa, hbk, hnd, hp, hle, ?_, ?_⟩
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

/-- Main loop invariant theorem for the packing model. -/
theorem packModel_post (tileAlign pageAlign effBankCap maxPinned : Nat) :
    ∀ (l : List WeightTensorDesc) (bid fl ll off host pinned : Nat)
      (binds : List TensorBankBinding) (banks : List VaBank)
      (rBanks : List VaBank) (rBinds : List TensorBankBinding) (rPinned : Nat),
    Inv tileAlign pageAlign effBankCap maxPinned bid off pinned binds banks →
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
    · -- `curOff = 0`: nothing open
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      have hoff : off = 0 := by simpa using (by assumption : (off == 0) = true)
      subst hoff
      refine ⟨post_of_closed hinv ?_, by simp⟩
      intro b hm
      obtain ⟨_, _, _, _, _, _, hb, _⟩ := hinv
      obtain ⟨h1, _, h3⟩ := hb b hm
      rcases h3 with ⟨_, h3⟩ | h3
      · omega
      · exact h3
    · have hoff : 0 < off := by
        have : ¬ off = 0 := by simpa using (by assumption : ¬ (off == 0) = true)
        omega
      obtain ⟨hid, htot, hp', hle'⟩ :=
        finalizeModel_spec pageAlign maxPinned bid fl ll off host pinned banks hinv.2.2.2.2.1
          hinv.2.2.2.2.2.1
      revert h hid htot hp' hle'
      generalize finalizeModel pageAlign maxPinned bid fl ll off host pinned = r
      obtain ⟨bk, p'⟩ := r
      intro h hid htot hp' hle'
      simp only at h hid htot hp' hle'
      split at h
      · exact absurd h (by simp)
      · rename_i hcap
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        obtain ⟨hinv', hclosed⟩ :=
          inv_close hinv hoff hid htot hp' hle' (Nat.le_of_not_gt hcap)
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
      · -- `curOff = 0`: start the current bank
        have hoff : off = 0 := by simpa using (by assumption : (off == 0) = true)
        subst hoff
        have hfresh : ∀ b ∈ binds, b.bankId < bid := by
          intro b hm
          obtain ⟨_, _, hbk, _, _, _, hb, _⟩ := hinv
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
        · -- extend the current bank
          obtain ⟨_, _, hbk, hnd, hp, hle, hb, hpw⟩ := hinv
          have hge : off ≤ alignUp off tileAlign := le_alignUp ht
          have hinv' : Inv tileAlign pageAlign effBankCap maxPinned bid
              (alignUp off tileAlign + t.byteLen) pinned
              ({ tensorName := t.name, layerIdx := t.layerIdx, bankId := bid,
                 offset := alignUp off tileAlign, byteLen := t.byteLen } :: binds) banks := by
            refine ⟨ht, hpa, hbk, hnd, hp, hle, ?_, ?_⟩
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
        · -- close the current bank and open a new one
          obtain ⟨hid, htot, hp', hle'⟩ :=
            finalizeModel_spec pageAlign maxPinned bid fl ll off host pinned banks hinv.2.2.2.2.1
              hinv.2.2.2.2.2.1
          revert h hid htot hp' hle'
          generalize finalizeModel pageAlign maxPinned bid fl ll off host pinned = r
          obtain ⟨bk, p'⟩ := r
          intro h hid htot hp' hle'
          simp only at h hid htot hp' hle'
          split at h
          · exact absurd h (by simp)
          · rename_i hcap
            obtain ⟨hinvc, _⟩ :=
              inv_close hinv hoff hid htot hp' hle' (Nat.le_of_not_gt hcap)
            have hfresh : ∀ b ∈ binds, b.bankId < bid + 1 := by
              intro b hm
              have := inv_bankId_le hinv b hm
              omega
            have hinv' := inv_fresh ⟨t.name, t.layerIdx, bid + 1, 0, t.byteLen⟩ hinvc hfresh rfl rfl hlen
            obtain ⟨hpost, hmap⟩ := ih _ _ _ _ _ _ _ _ _ _ _ hinv' h
            exact ⟨hpost, hmap.trans (hproj _ rfl rfl rfl)⟩

/-- `packModel` result specialised to the initial state used by `planVaBanks`. -/
theorem packModel_post_init (tileAlign pageAlign effBankCap maxPinned : Nat)
    (ht : 0 < tileAlign) (hpa : 0 < pageAlign) (l : List WeightTensorDesc)
    (rBanks : List VaBank) (rBinds : List TensorBankBinding) (rPinned : Nat)
    (h : packModel tileAlign pageAlign effBankCap maxPinned l 0 0 0 0 0 0 [] [] =
      some (rBanks, rBinds, rPinned)) :
    Post tileAlign pageAlign effBankCap maxPinned rBanks rBinds rPinned ∧
    rBinds.map (fun b => (b.tensorName, b.layerIdx, b.byteLen)) =
      l.map (fun d => (d.name, d.layerIdx, d.byteLen)) := by
  have hinv : Inv tileAlign pageAlign effBankCap maxPinned 0 0 0 [] [] := by
    refine ⟨ht, hpa, ?_, ?_, ?_, Nat.zero_le _, ?_, List.Pairwise.nil⟩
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
        -- Transfer from the private `packTensorsAux` to the public `packModel`.
        have hmodel := packModel_of_eq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hpack
          (by intros; rfl) (by intros; rfl)
        obtain ⟨⟨hnd, hp, hle, hbk, hpw, hb⟩, hmap⟩ :=
          packModel_post_init _ _ _ _ ht hpa tensors banks bindings pinnedRaw hmodel
        refine ⟨ht, hpa, hmap, hnd, rfl, rfl, hp ▸ hle, ?_, hpw, hb⟩
        intro bank hm
        obtain ⟨h1, h2, h3⟩ := hbk bank hm
        exact ⟨h1, h2, Nat.le_trans h3 hcapWin, fun hbits => Nat.le_trans h3 (hcap32 hbits)⟩

end LeanInfer.Proofs
