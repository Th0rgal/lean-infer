import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena

namespace LeanInfer.Planner

open LeanInfer.Targets

/-- Residency tier for a contiguous weight bank:
    - `pinnedRpcmem`: Pinned zero-copy ION/DMA-BUF `rpcmem` bank mapped into CDSP VA window.
    - `pagedOdirectRing`: Cold bank streamed via 4096B-aligned `O_DIRECT` ring when total model
      weights exceed `target.maxPinnedRpcmemBytes`. -/
inductive BankResidency where
  | pinnedRpcmem
  | pagedOdirectRing
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Input weight tensor descriptor fed to the compile-time VA bank partitioner. -/
structure WeightTensorDesc where
  name     : String
  layerIdx : Nat
  byteLen  : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Resolved placement of one weight tensor inside a specific VA bank. -/
structure TensorBankBinding where
  tensorName : String
  layerIdx   : Nat
  bankId     : Nat
  offset     : Nat
  byteLen    : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Contiguous 4096B-aligned weight bank bounded by `target.vaWindowBytes`
    (and `< 2^31` on 32-bit targets for signed `i32` GEP / `int32_t` safety). -/
structure VaBank where
  bankId          : Nat
  firstLayer      : Nat
  lastLayer       : Nat
  hostFileOffset  : Nat
  totalBytes      : Nat
  residency       : BankResidency
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Sum of `totalBytes` across all banks in `banks`. -/
def sumAllBankBytes (banks : List VaBank) : Nat :=
  banks.foldl (fun acc b => acc + b.totalBytes) 0

/-- Sum of `totalBytes` across `.pinnedRpcmem` banks in `banks`. -/
def sumPinnedBankBytes (banks : List VaBank) : Nat :=
  banks.foldl (fun acc b =>
    match b.residency with
    | .pinnedRpcmem     => acc + b.totalBytes
    | .pagedOdirectRing => acc) 0

/-- Complete compile-time weight bank schedule. -/
structure VaBankPlan where
  banks       : List VaBank
  bindings    : List TensorBankBinding
  pinnedBytes : Nat
  totalBytes  : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

private def finalizeBank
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

private def packTensorsAux
    (tileAlign pageAlign effBankCap maxPinned : Nat)
    (curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar : Nat)
    (accBindings : List TensorBankBinding)
    (accBanks : List VaBank) :
    List WeightTensorDesc → Option (List VaBank × List TensorBankBinding × Nat)
  | [] =>
    if curOff == 0 then
      some (accBanks.reverse, accBindings.reverse, pinnedSoFar)
    else
      let (lastBank, pinnedFinal) :=
        finalizeBank pageAlign maxPinned curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar
      if lastBank.totalBytes > effBankCap then
        none
      else
        some ((lastBank :: accBanks).reverse, accBindings.reverse, pinnedFinal)
  | t :: rest =>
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
      packTensorsAux tileAlign pageAlign effBankCap maxPinned
        curBankId t.layerIdx t.layerIdx t.byteLen hostOff pinnedSoFar
        (bind :: accBindings) accBanks rest
    else
      let alignedOff := alignUp curOff tileAlign
      let candEndAligned := alignUp (alignedOff + t.byteLen) pageAlign
      -- Split early if keeping the current bank under the remaining `maxPinned` ceiling
      -- lets us pin `curOff` in `rpcmem` instead of spilling the whole bank to `pagedOdirectRing`.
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
        packTensorsAux tileAlign pageAlign effBankCap maxPinned
          curBankId curFirstLayer nextLast (alignedOff + t.byteLen) hostOff pinnedSoFar
          (bind :: accBindings) accBanks rest
      else
        let (closedBank, pinnedNext) :=
          finalizeBank pageAlign maxPinned curBankId curFirstLayer curLastLayer curOff hostOff pinnedSoFar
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
          packTensorsAux tileAlign pageAlign effBankCap maxPinned
            nextBankId t.layerIdx t.layerIdx t.byteLen nextHostOff pinnedNext
            (bind :: accBindings) (closedBank :: accBanks) rest

/-- Partition model weight tensors into `4096`-byte-aligned banks bounded by BOTH
    `target.vaWindowBytes` and (on 32-bit targets) `2^31 - 4096` (signed `i32` safe),
    maximizing `.pinnedRpcmem` utilization under `target.maxPinnedRpcmemBytes`. -/
def planVaBanks (target : TargetProfile) (tensors : List WeightTensorDesc) : Option VaBankPlan :=
  let tileAlign := target.tileAlignBytes
  let pageAlign := target.directIoPageBytes
  if tileAlign == 0 || pageAlign == 0 || pageAlign % tileAlign != 0 || target.vaWindowBytes == 0 then
    none
  else
    let effCap :=
      if target.pointerBits ≤ 32 then
        Nat.min target.vaWindowBytes 2147479552  -- 2^31 - 4096 (< 2^31 signed i32 max)
      else
        target.vaWindowBytes
    if effCap == 0 then
      none
    else
      match packTensorsAux tileAlign pageAlign effCap target.maxPinnedRpcmemBytes 0 0 0 0 0 0 [] [] tensors with
      | none => none
      | some (banks, bindings, _) =>
        let pinnedBytes := sumPinnedBankBytes banks
        let totalBytes  := sumAllBankBytes banks
        some {
          banks       := banks
          bindings    := bindings
          pinnedBytes := pinnedBytes
          totalBytes  := totalBytes
        }

end LeanInfer.Planner
