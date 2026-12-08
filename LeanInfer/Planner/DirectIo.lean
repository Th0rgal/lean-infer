import LeanInfer.IR.BlockGraph

namespace LeanInfer.Planner

open LeanInfer.IR

/-- Validated 4 KB flash-page-aligned `O_DIRECT` UFS `pread` request for external n-gram memory (Engram).
    Because `rowsPerPage` rows are packed entirely inside one `pageBytes` container (4096 B),
    no lookup ever straddles two flash pages (`byteLen = pageBytes`). -/
structure DirectIoReadReq where
  rowIdx        : Nat
  pageOffset    : Nat
  byteLen       : Nat
  inPageSlot    : Nat
  slotByteOff   : Nat
  slotByteLen   : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Compute a single-page `O_DIRECT` read descriptor for `rowIdx` in an `HQ_PAGE` Engram shard.
    Fails closed (`none`) if page geometry is invalid, `pageBytes` is not a nonzero multiple of
    `osDirectAlign` (4096 B), `rowsPerPage * rowBytes > pageBytes`, or `rowIdx` is out of bounds. -/
def planEngramPageRead
    (hook : EngramHookSpec)
    (rowPackedBytes : Nat)
    (fileTotalBytes : Nat)
    (osDirectAlign : Nat := 4096)
    (rowIdx : Nat) : Option DirectIoReadReq :=
  if osDirectAlign == 0 || hook.pageBytes == 0 || hook.rowsPerPage == 0 || rowPackedBytes == 0 then
    none
  else if hook.pageBytes % osDirectAlign != 0 then
    none
  else if hook.rowsPerPage * rowPackedBytes > hook.pageBytes then
    none
  else if rowIdx ≥ hook.numRows then
    none
  else
    let pageIdx     := rowIdx / hook.rowsPerPage
    let inPageSlot  := rowIdx % hook.rowsPerPage
    let pageOffset  := pageIdx * hook.pageBytes
    let slotByteOff := inPageSlot * rowPackedBytes
    if pageOffset + hook.pageBytes ≤ fileTotalBytes then
      some {
        rowIdx      := rowIdx
        pageOffset  := pageOffset
        byteLen     := hook.pageBytes
        inPageSlot  := inPageSlot
        slotByteOff := slotByteOff
        slotByteLen := rowPackedBytes
      }
    else
      none

end LeanInfer.Planner
