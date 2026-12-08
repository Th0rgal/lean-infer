import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena

namespace LeanInfer.Planner

open LeanInfer.Targets

/-- Residency tier for a contiguous weight bank:
    - `pinnedRpcmem`: Pinned zero-copy ION/DMA-BUF `rpcmem` bank mapped into CDSP VA window.
    - `pagedOdirectRing`: Cold bank streamed via double-buffered `O_DIRECT` ring when operating
      under a constrained `maxPinnedRpcmemBytes` budget (e.g., 3.9 GiB multitasking mode on 16 GB Android). -/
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

/-- Contiguous weight bank bounded by `target.vaWindowBytes` (`<= 3.5 GiB` on 32-bit Hexagon CDSP). -/
structure VaBank where
  bankId     : Nat
  firstLayer : Nat
  lastLayer  : Nat
  totalBytes : Nat
  residency  : BankResidency
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Complete compile-time weight bank schedule. -/
structure VaBankPlan where
  banks       : List VaBank
  bindings    : List TensorBankBinding
  pinnedBytes : Nat
  totalBytes  : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Assign residency tiers to finalized banks without exceeding `maxPinnedBytes`. -/
def assignBankResidency (maxPinnedBytes : Nat) : List VaBank → Nat → List VaBank × Nat
  | [], pinnedAcc => ([], pinnedAcc)
  | b :: rest, pinnedAcc =>
    if pinnedAcc + b.totalBytes ≤ maxPinnedBytes then
      let b' := { b with residency := .pinnedRpcmem }
      let (rest', finalPinned) := assignBankResidency maxPinnedBytes rest (pinnedAcc + b.totalBytes)
      (b' :: rest', finalPinned)
    else
      let b' := { b with residency := .pagedOdirectRing }
      let (rest', finalPinned) := assignBankResidency maxPinnedBytes rest pinnedAcc
      (b' :: rest', finalPinned)

private def packTensorsAux
    (align vaLimit : Nat)
    (curBankId curFirstLayer curLastLayer curOff : Nat)
    (accBindings : List TensorBankBinding)
    (accBanks : List VaBank) :
    List WeightTensorDesc → Option (List VaBank × List TensorBankBinding)
  | [] =>
    let finalBanks :=
      if curOff == 0 then accBanks.reverse
      else (accBanks.cons {
        bankId     := curBankId
        firstLayer := curFirstLayer
        lastLayer  := curLastLayer
        totalBytes := curOff
        residency  := .pinnedRpcmem
      }).reverse
    some (finalBanks, accBindings.reverse)
  | t :: rest =>
    if t.byteLen == 0 || t.byteLen > vaLimit then
      none
    else
      let alignedOff := alignUp curOff align
      if curOff > 0 && alignedOff + t.byteLen ≤ vaLimit then
        let bind : TensorBankBinding := {
          tensorName := t.name
          layerIdx   := t.layerIdx
          bankId     := curBankId
          offset     := alignedOff
          byteLen    := t.byteLen
        }
        let nextLast := Nat.max curLastLayer t.layerIdx
        packTensorsAux align vaLimit curBankId curFirstLayer nextLast (alignedOff + t.byteLen)
          (bind :: accBindings) accBanks rest
      else if curOff == 0 then
        let bind : TensorBankBinding := {
          tensorName := t.name
          layerIdx   := t.layerIdx
          bankId     := curBankId
          offset     := 0
          byteLen    := t.byteLen
        }
        packTensorsAux align vaLimit curBankId t.layerIdx t.layerIdx t.byteLen
          (bind :: accBindings) accBanks rest
      else
        let closedBank : VaBank := {
          bankId     := curBankId
          firstLayer := curFirstLayer
          lastLayer  := curLastLayer
          totalBytes := curOff
          residency  := .pinnedRpcmem
        }
        let nextBankId := curBankId + 1
        let bind : TensorBankBinding := {
          tensorName := t.name
          layerIdx   := t.layerIdx
          bankId     := nextBankId
          offset     := 0
          byteLen    := t.byteLen
        }
        packTensorsAux align vaLimit nextBankId t.layerIdx t.layerIdx t.byteLen
          (bind :: accBindings) (closedBank :: accBanks) rest

/-- Partition model weight tensors into `<= target.vaWindowBytes` aligned banks and enforce
    `pinnedBytes <= target.maxPinnedRpcmemBytes`. Fails closed (`none`) if any single tensor
    exceeds `target.vaWindowBytes`, has zero size, or `target.tileAlignBytes = 0`. -/
def planVaBanks (target : TargetProfile) (tensors : List WeightTensorDesc) : Option VaBankPlan :=
  if target.tileAlignBytes == 0 || target.vaWindowBytes == 0 then
    none
  else
    match packTensorsAux target.tileAlignBytes target.vaWindowBytes 0 0 0 0 [] [] tensors with
    | none => none
    | some (rawBanks, bindings) =>
      let (banks, pinnedBytes) := assignBankResidency target.maxPinnedRpcmemBytes rawBanks 0
      let totalBytes := banks.foldl (fun acc b => acc + b.totalBytes) 0
      some {
        banks       := banks
        bindings    := bindings
        pinnedBytes := pinnedBytes
        totalBytes  := totalBytes
      }

end LeanInfer.Planner
