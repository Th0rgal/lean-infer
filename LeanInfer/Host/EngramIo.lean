import LeanInfer.Planner.DirectIo
import LeanInfer.Host.OdirectFfi
import LeanSys.Par

/-!
# Engram row I/O

Reads `HQ_PAGE` Engram rows with one 4 KB `O_DIRECT` `pread` per row, using the descriptor from
`LeanInfer.Planner.planEngramPageRead` (proved sound in `planEngramPageRead_sound`). No page cache
is filled, and a row is returned only when the whole page was read. Batches are prefetched on
worker threads with `LeanSys.Par.parMapWave`, either blocking or as a background `Task`.

Usage rules (not enforced by types): build shards only with `EngramShard.openPath`, read only
through `readRow` / `prefetch` / `prefetchAsync`, and call `close` only after every
`prefetchAsync` task on the shard has been awaited (the descriptor number could otherwise be
reused). The C shim still bounds every read (alignment, size, EOF) independently.
-/

namespace LeanInfer.Host

open LeanInfer.IR
open LeanInfer.Planner

/-- `O_DIRECT` user-buffer alignment requested from the planner (the C shim allocates a
    4096-aligned bounce buffer for every read). -/
def engramBufferAlign : Nat := ufsDirectPageAlign

/-- An open Engram shard: its hook geometry, `O_DIRECT` descriptor and file size. -/
structure EngramShard where
  hook      : EngramHookSpec
  fd        : UInt32
  fileBytes : Nat

/-- Open `path` with `O_DIRECT`. Fails (and closes the descriptor) unless the file covers every page
    the hook geometry needs, i.e. unless the planner accepts row `0` of head `0`. -/
def EngramShard.openPath (hook : EngramHookSpec) (path : String) : IO EngramShard := do
  let fd ← odirectOpen path
  try
    let size := (← odirectSize fd).toNat
    match planEngramPageRead hook size engramBufferAlign 0 0 with
    | some _ => return { hook := hook, fd := fd, fileBytes := size }
    | none => throw (IO.userError s!"EngramIo: {path} ({size} B) does not fit the hook geometry")
  catch e =>
    odirectClose fd
    throw e

/-- Close the shard's descriptor. -/
def EngramShard.close (sh : EngramShard) : IO Unit :=
  odirectClose sh.fd

/-- The planned page read for `(headIdx, rowIdx)`, or an error when the planner rejects it. -/
def EngramShard.plan (sh : EngramShard) (headIdx rowIdx : Nat) : Except String DirectIoReadReq :=
  match planEngramPageRead sh.hook sh.fileBytes engramBufferAlign headIdx rowIdx with
  | some req => .ok req
  | none => .error s!"EngramIo: planner rejected head {headIdx} row {rowIdx}"

/-- Read one packed row: a single page-aligned `O_DIRECT` read of `req.byteLen` bytes at
    `req.pageOffset`, then the `[slotByteOff, slotByteOff + slotByteLen)` slot of that page. -/
def EngramShard.readRow (sh : EngramShard) (headIdx rowIdx : Nat) : IO ByteArray := do
  match sh.plan headIdx rowIdx with
  | .error msg => throw (IO.userError msg)
  | .ok req =>
    let page ← odirectPread sh.fd req.pageOffset.toUInt64 req.byteLen.toUSize
    if page.size != req.byteLen then
      throw (IO.userError s!"EngramIo: page read returned {page.size} of {req.byteLen} B")
    return page.extract req.slotByteOff (req.slotByteOff + req.slotByteLen)

/-- Read every `(headIdx, rowIdx)` of `rows` on at most `maxWorkers` threads, results in input order.
    Any failed read fails the whole batch. -/
def EngramShard.prefetch (sh : EngramShard) (rows : Array (Nat × Nat)) (maxWorkers : Nat) :
    IO (Array ByteArray) :=
  LeanSys.Par.parMapWave maxWorkers rows fun (h, r) => sh.readRow h r

/-- Start `prefetch` on a dedicated background thread so decode can overlap the next token's
    Engram reads; `IO.wait` the task to collect the rows. -/
def EngramShard.prefetchAsync (sh : EngramShard) (rows : Array (Nat × Nat)) (maxWorkers : Nat) :
    BaseIO (Task (Except IO.Error (Array ByteArray))) :=
  IO.asTask (prio := .dedicated) (sh.prefetch rows maxWorkers)

end LeanInfer.Host
