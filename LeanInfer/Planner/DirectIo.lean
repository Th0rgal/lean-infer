import LeanInfer.IR.BlockGraph

namespace LeanInfer.Planner

open LeanInfer.IR

/-- Canonical Linux / UFS 4.0 `O_DIRECT` logical block & flash page alignment (4096 B). -/
def ufsDirectPageAlign : Nat := 4096

/-- Validated 4 KB flash-page-aligned `O_DIRECT` UFS `pread` request for 1 hash-head lookup
    in an `HQ_PAGE` external n-gram table (Engram 20B).
    Carries the destination user-buffer alignment (`bufferAlign`) alongside file page offset,
    transfer length, and intra-page aligned slot coordinates. -/
structure DirectIoReadReq where
  headIdx     : Nat
  rowIdx      : Nat
  bufferAlign : Nat
  pageOffset  : Nat
  byteLen     : Nat
  inPageSlot  : Nat
  slotByteOff : Nat
  slotByteLen : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Compute a single-page 4096B `O_DIRECT` read descriptor for `(headIdx, rowIdx)` in an `HQ_PAGE`
    Engram shard. Fails closed (`none`) unless:
    1. `hook.pageBytes = 4096` (exact UFS flash page),
    2. `bufferAlign` is a nonzero multiple of `4096` (Linux `O_DIRECT` user-buffer requirement),
    3. `hook.rowPackedBytes` is a nonzero multiple of `hook.slotAlignBytes`,
    4. `hook.rowsPerPage * hook.rowPackedBytes ≤ hook.pageBytes`,
    5. `fileTotalBytes` covers all `ceil(numRows / rowsPerPage)` pages (no silent EOF truncation),
    6. `headIdx < hook.numHashHeads` and `rowIdx < hook.numRows`. -/
def planEngramPageRead
    (hook : EngramHookSpec)
    (fileTotalBytes : Nat)
    (bufferAlign : Nat)
    (headIdx rowIdx : Nat) : Option DirectIoReadReq :=
  if hook.pageBytes != ufsDirectPageAlign ||
     hook.rowsPerPage == 0 ||
     hook.rowPackedBytes == 0 ||
     hook.slotAlignBytes == 0 ||
     bufferAlign == 0 then
    none
  else if bufferAlign % ufsDirectPageAlign != 0 then
    none
  else if hook.rowPackedBytes % hook.slotAlignBytes != 0 then
    none
  else if hook.rowsPerPage * (hook.rowPackedBytes + hook.scaleBytesPerRow) + hook.headerBytes > hook.pageBytes then
    none
  else if headIdx ≥ hook.numHashHeads || rowIdx ≥ hook.numRows then
    none
  else
    let totalPagesReq := (hook.numRows + hook.rowsPerPage - 1) / hook.rowsPerPage
    if totalPagesReq * hook.pageBytes > fileTotalBytes then
      none
    else
      let pageIdx     := rowIdx / hook.rowsPerPage
      let inPageSlot  := rowIdx % hook.rowsPerPage
      let pageOffset  := pageIdx * hook.pageBytes
      let slotByteOff := inPageSlot * hook.rowPackedBytes
      if pageOffset + hook.pageBytes ≤ fileTotalBytes then
        some {
          headIdx     := headIdx
          rowIdx      := rowIdx
          bufferAlign := bufferAlign
          pageOffset  := pageOffset
          byteLen     := hook.pageBytes
          inPageSlot  := inPageSlot
          slotByteOff := slotByteOff
          slotByteLen := hook.rowPackedBytes
        }
      else
        none

end LeanInfer.Planner
