import LeanInfer.Host.EngramIo

/-!
# `linfer-host-test`

Self-test of the `O_DIRECT` shim and the Engram reader on a synthetic shard written to a temporary
directory: every row of every page is read back through `O_DIRECT` and compared with the bytes
written, and the shim's fail-closed paths (misaligned, oversized and past-EOF reads, short files,
out-of-range rows, missing files) must all raise errors.
-/

namespace LeanInfer.Host.Test

open LeanInfer.IR

/-- Small synthetic geometry with the real page layout: 3 pages, the last one partly filled. -/
def testHook : EngramHookSpec := {
  anchorLayer := 1, numHashHeads := 2, numRows := 130, embedDim := 128,
  rowPackedBytes := 64, slotAlignBytes := 64, rowsPerPage := 60 }

def pageCount : Nat := (testHook.numRows + testHook.rowsPerPage - 1) / testHook.rowsPerPage

/-- Byte `j` of packed row `r` in the synthetic shard. -/
def rowByte (r j : Nat) : UInt8 := ((r * 31 + j * 7 + 5) % 251).toUInt8

/-- Synthetic shard image: `pageCount` pages of 4096 B, row `r` at
    `(r / rowsPerPage) * 4096 + (r % rowsPerPage) * 64`, all other bytes `0xEE`. -/
def shardImage : ByteArray := Id.run do
  let mut img := ByteArray.mk (Array.replicate (pageCount * 4096) 0xEE)
  for r in [0:testHook.numRows] do
    let base := (r / testHook.rowsPerPage) * 4096 + (r % testHook.rowsPerPage) * testHook.rowPackedBytes
    for j in [0:testHook.rowPackedBytes] do
      img := img.set! (base + j) (rowByte r j)
  return img

def expectedRow (r : Nat) : ByteArray :=
  ByteArray.mk ((List.range testHook.rowPackedBytes).map (rowByte r)).toArray

/-- `true` iff `act` raises an IO error. -/
def fails {α : Type} (act : IO α) : IO Bool := do
  try
    discard act
    return false
  catch _ =>
    return true

def check (name : String) (ok : Bool) : IO Bool := do
  IO.println s!"  [{if ok then "ok" else "FAIL"}] {name}"
  return ok

/-- Checks on an open shard (rows, prefetch, raw-read rejections). -/
def shardChecks (sh : EngramShard) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  results := results.push (← check s!"open O_DIRECT shard ({sh.fileBytes} B)" (sh.fileBytes == pageCount * 4096))
  let mut allRows := true
  for r in [0:testHook.numRows] do
    let row ← sh.readRow (r % testHook.numHashHeads) r
    if row.data != (expectedRow r).data then allRows := false
  results := results.push (← check s!"all {testHook.numRows} rows read back exactly" allRows)
  let batch := (Array.range testHook.numRows).map fun r => (r % testHook.numHashHeads, testHook.numRows - 1 - r)
  let got ← sh.prefetch batch 4
  let batchOk := got.size == batch.size &&
    (got.zip batch).all fun (b, (_, r)) => b.data == (expectedRow r).data
  results := results.push (← check "parallel prefetch (4 workers) in input order" batchOk)
  let task ← sh.prefetchAsync #[(0, 0), (1, 59), (0, 60), (1, 129)] 2
  let asyncOk ← match ← IO.wait task with
    | .ok rows => pure (rows.map (·.data) == #[0, 59, 60, 129].map (fun r => (expectedRow r).data))
    | .error _ => pure false
  results := results.push (← check "async prefetch task" asyncOk)
  let page0 ← odirectPread sh.fd 0 4096
  results := results.push (← check "raw page read is exactly 4096 B" (page0.size == 4096 && page0.get! 4095 == 0xEE))
  results := results.push (← check "misaligned offset rejected" (← fails (odirectPread sh.fd 1 4096)))
  results := results.push (← check "misaligned length rejected" (← fails (odirectPread sh.fd 0 100)))
  results := results.push (← check "zero length rejected" (← fails (odirectPread sh.fd 0 0)))
  results := results.push (← check "length over 1 MiB rejected" (← fails (odirectPread sh.fd 0 (2 * 1048576))))
  results := results.push (← check "read past EOF rejected" (← fails (odirectPread sh.fd (pageCount * 4096).toUInt64 4096)))
  results := results.push (← check "read straddling EOF rejected" (← fails (odirectPread sh.fd ((pageCount - 1) * 4096).toUInt64 8192)))
  results := results.push (← check "row out of range rejected" (← fails (sh.readRow 0 testHook.numRows)))
  results := results.push (← check "head out of range rejected" (← fails (sh.readRow testHook.numHashHeads 0)))
  return results

/-- All checks; the shard descriptor is closed even when a check throws. -/
def runOn (dir path shortPath : System.FilePath) : IO Bool := do
  let sh ← EngramShard.openPath testHook path.toString
  let mut results ← try shardChecks sh finally sh.close
  results := results.push (← check "short shard rejected at open" (← fails (EngramShard.openPath testHook shortPath.toString)))
  results := results.push (← check "missing file rejected" (← fails (EngramShard.openPath testHook (dir / "missing.bin").toString)))
  let passed := results.filter id |>.size
  IO.println s!"[linfer-host-test] {passed}/{results.size} checks passed"
  return passed == results.size

/-- Write the synthetic shards to `dir`, run every check, and always try to remove both files
    (a failed removal never masks the original error or skips the other file). -/
def run (dir : System.FilePath) : IO Bool := do
  let path := dir / "engram_test.bin"
  let shortPath := dir / "engram_short.bin"
  try
    IO.FS.writeBinFile path shardImage
    IO.FS.writeBinFile shortPath (shardImage.extract 0 (2 * 4096))
    runOn dir path shortPath
  finally
    for f in [path, shortPath] do
      try IO.FS.removeFile f catch _ => pure ()

end LeanInfer.Host.Test

/-- Entry point for `linfer-host-test [dir]` (default directory `/var/tmp`, which must support `O_DIRECT`). -/
def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath := match args with
    | [d] => d
    | _ => "/var/tmp"
  try
    if ← LeanInfer.Host.Test.run dir then
      IO.println "[linfer-host-test] PASS"
      return 0
    else
      IO.println "[linfer-host-test] FAIL"
      return 1
  catch e =>
    IO.eprintln s!"[linfer-host-test] ERROR: {e}"
    return 1
