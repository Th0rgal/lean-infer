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
through `readRow` / `prefetch` / `prefetchAsync` / `readDecodedRow` / `prefetchDecodedRows`, and
call `close` only after every `prefetchAsync` task on the shard has been awaited (the descriptor
number could otherwise be reused). The C shim still bounds every read (alignment, size, EOF)
independently.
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

private def hqPageU16LE (b : ByteArray) (off : Nat) : UInt16 :=
  (b.get! off).toUInt16 ||| ((b.get! (off + 1)).toUInt16 <<< 8)

private def hqPageU32LE (b : ByteArray) (off : Nat) : UInt32 :=
  (hqPageU16LE b off).toUInt32 ||| ((hqPageU16LE b (off + 2)).toUInt32 <<< 16)

private def hqPageFp16ToFloat (h : UInt16) : Float :=
  let sgn : Float := if (h &&& 0x8000) != 0 then -1.0 else 1.0
  let exp : Nat := ((h >>> 10) &&& 0x1F).toNat
  let mant : Nat := (h &&& 0x3FF).toNat
  if exp == 0 then
    if mant == 0 then sgn * 0.0 else sgn * Float.scaleB (Float.ofNat mant) (-24)
  else if exp == 31 then
    if mant == 0 then sgn * (1.0 / 0.0) else 0.0 / 0.0
  else
    sgn * Float.scaleB (1.0 + Float.ofNat mant / 1024.0) ((Int.ofNat exp) - 15)

private def hqPageCrcTable : Array UInt32 := Id.run do
  let mut tbl : Array UInt32 := Array.mkEmpty 256
  for i in [:256] do
    let mut c : UInt32 := i.toUInt32
    for _ in [:8] do
      c := if (c &&& 1) != 0 then (c >>> 1) ^^^ 0xEDB88320 else c >>> 1
    tbl := tbl.push c
  return tbl

private def hqPageCrc32 (bytes : ByteArray) (lo hi : Nat) : UInt32 := Id.run do
  let tbl := hqPageCrcTable
  let mut c : UInt32 := 0xFFFFFFFF
  for i in [lo:hi] do
    let idx := ((c ^^^ (bytes.get! i).toUInt32) &&& 0xFF).toNat
    c := (c >>> 8) ^^^ tbl[idx]!
  return c ^^^ 0xFFFFFFFF

/-- Read, CRC32-verify (`LIPG` `HQ_PAGE`), and dequantize one 128-dim Engram row via `O_DIRECT`. -/
def EngramShard.readDecodedRow (sh : EngramShard) (headIdx rowIdx : Nat) : IO (Array Float) := do
  match sh.plan headIdx rowIdx with
  | .error msg => throw (IO.userError msg)
  | .ok req =>
    let page ← odirectPread sh.fd req.pageOffset.toUInt64 req.byteLen.toUSize
    if page.size != 4096 then
      throw (IO.userError s!"EngramIo: page read returned {page.size} B (expected 4096)")
    let expPageIdx := rowIdx / sh.hook.rowsPerPage
    let magic := hqPageU32LE page 4080
    let gotIdx := (hqPageU32LE page 4084).toNat
    let rowCnt := (hqPageU16LE page 4088).toNat
    let dim := (hqPageU16LE page 4090).toNat
    let crc := hqPageU32LE page 4092
    if magic != 0x4750494C || gotIdx != expPageIdx || req.inPageSlot ≥ rowCnt ||
       rowCnt > 60 || dim != 128 || crc != hqPageCrc32 page 0 4092 then
      throw (IO.userError s!"EngramIo: HQ_PAGE integrity failure at page {expPageIdx} slot {req.inPageSlot}")
    let sc0 := hqPageFp16ToFloat (hqPageU16LE page (3840 + (req.inPageSlot * 2) * 2))
    let sc1 := hqPageFp16ToFloat (hqPageU16LE page (3840 + (req.inPageSlot * 2 + 1) * 2))
    let mut out : Array Float := Array.mkEmpty 128
    for i in [:128] do
      let b := (page.get! (req.slotByteOff + i / 2)).toNat
      let u := if i % 2 == 0 then b % 16 else b / 16
      let sc := if i < 64 then sc0 else sc1
      out := out.push (sc * (Float.ofNat u - 8.0))
    return out

/-- Parallel `O_DIRECT` fetch + `HQ_PAGE` CRC32 verification + FP32 dequantization across `maxWorkers` threads. -/
def EngramShard.prefetchDecodedRows (sh : EngramShard) (rows : Array (Nat × Nat)) (maxWorkers : Nat) :
    IO (Array (Array Float)) :=
  LeanSys.Par.parMapWave maxWorkers rows fun (h, r) => sh.readDecodedRow h r

end LeanInfer.Host
