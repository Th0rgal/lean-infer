import LeanInfer.Contracts.PrefixCache
import LeanInfer.Host.OdirectFfi

/-!
# 4 KB UFS prefix cache

A prefix cache is one file of `capacityBytes`, a multiple of 4096. Entries are stored only when
`PrefixCacheLayout` accepts them: `offsetBytes` and `byteLen` are multiples of 4096, the span
fits, and it does not overlap an entry already stored. Reads go through the read-only `O_DIRECT`
shim (`odirectPread`). Writes use in-place positional I/O on an `IO.FS.Handle` opened
`.readWrite` (no `O_TRUNC`): the file is created by writing zeroed 4 KB pages, and `writeEntry`
seeks to `e.offsetBytes` and writes only `data`. `LeanSys.Posix` exposes `pread` / `writeAll`
but not `pwrite`, `lseek`, or `ftruncate`, so the positional write stays on `IO.FS.Handle`.
-/

namespace LeanInfer.Host

open LeanInfer.Contracts

/-- Open prefix-cache file plus the entries accepted so far. -/
structure PrefixCacheStore where
  path : System.FilePath
  fd : UInt32
  layout : PrefixCacheLayout

def prefixCacheError (msg : String) : IO.Error :=
  IO.userError s!"PrefixCache: {msg}"

/-- Zero page reused while creating the file. Never the whole capacity. -/
private def zeroPage : ByteArray :=
  ByteArray.mk (Array.replicate prefixPageBytes 0)

/-- Write `page` exactly `pages` times at the current cursor. -/
private def writePages (h : IO.FS.Handle) : Nat → IO Unit
  | 0 => pure ()
  | n + 1 => do
    h.write zeroPage
    writePages h n

/-- Create `path` as `capacityBytes` zero bytes, written 4 KB at a time (no `Array.replicate` of
    the whole file), and open it `O_DIRECT`. `capacityBytes` must be a positive multiple of 4096.
    The create handle is `.write` only to make the file; later writes reopen `.readWrite`. -/
def PrefixCacheStore.create (path : System.FilePath) (capacityBytes : Nat) : IO PrefixCacheStore := do
  if capacityBytes == 0 || capacityBytes % prefixPageBytes != 0 then
    throw (prefixCacheError s!"capacity {capacityBytes} is not a positive multiple of 4096")
  let h ← IO.FS.Handle.mk path .write
  writePages h (capacityBytes / prefixPageBytes)
  h.flush
  let fd ← odirectOpen path.toString
  return { path := path, fd := fd, layout := { capacityBytes := capacityBytes, entries := [] } }

def PrefixCacheStore.close (st : PrefixCacheStore) : IO Unit :=
  odirectClose st.fd

/-- `true` iff `data.size` equals `e.byteLen` and adding `e` keeps the layout valid. -/
def PrefixCacheStore.accepts (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) : Bool :=
  data.size == e.byteLen &&
    ({ st.layout with entries := st.layout.entries ++ [e] }).validBool

/-- Move the read/write cursor to `off` without rewriting the prefix. `Handle` has no `seek`, so
    this reads and discards `off` bytes from the start of a `.readWrite` handle (cursor starts at
    0, and `.readWrite` does not set `O_TRUNC`). -/
private def seekRead (h : IO.FS.Handle) (off : Nat) : IO Unit := do
  if off == 0 then
    pure ()
  else
    let got ← h.read off.toUSize
    if got.size != off then
      throw (prefixCacheError s!"seek read {got.size} bytes, wanted {off}")

/-- Append `e` and write its pages in place at `e.offsetBytes`. Refuses an entry the layout
    contract rejects, whose byte length does not match `data`, or whose span does not fit the
    file that was created. Does not read the file into RAM and does not truncate it. -/
def PrefixCacheStore.writeEntry (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) :
    IO PrefixCacheStore := do
  if !st.accepts e data then
    throw (prefixCacheError "entry rejected (alignment, overlap, bounds, or length)")
  if st.layout.capacityBytes == 0 || st.layout.capacityBytes % prefixPageBytes != 0 then
    throw (prefixCacheError s!"capacity {st.layout.capacityBytes} is not a positive multiple of 4096")
  if e.offsetBytes + e.byteLen > st.layout.capacityBytes then
    throw (prefixCacheError "entry span exceeds capacity")
  let fileBytes ← odirectSize st.fd
  if fileBytes.toNat != st.layout.capacityBytes then
    throw (prefixCacheError s!"file is {fileBytes.toNat} bytes, layout capacity is {st.layout.capacityBytes}")
  let h ← IO.FS.Handle.mk st.path .readWrite
  seekRead h e.offsetBytes
  h.write data
  h.flush
  return { st with layout := { st.layout with entries := st.layout.entries ++ [e] } }

/-- Read `e.byteLen` bytes at `e.offsetBytes` through `O_DIRECT`. -/
def PrefixCacheStore.readEntry (st : PrefixCacheStore) (e : PrefixCacheEntry) : IO ByteArray := do
  if !e.alignedBool st.layout.capacityBytes then
    throw (prefixCacheError "read of an unaligned entry")
  odirectPread st.fd e.offsetBytes.toUInt64 e.byteLen.toUSize

/-- Longest stored token prefix of `query`, or `none`. -/
def PrefixCacheStore.lookup (st : PrefixCacheStore) (query : List Nat) : Option PrefixCacheEntry :=
  lookupPrefix st.layout query

/-- FNV-1a 64 of the token list, returned as `Nat`. Stored on the entry; lookup does not use it. -/
def prefixHashOf (tokens : List Nat) : Nat :=
  let rec go (acc : UInt64) : List Nat → UInt64
    | [] => acc
    | t :: ts =>
      go ((acc ^^^ t.toUInt64) * 0x100000001b3) ts
  (go 0xcbf29ce484222325 tokens).toNat

end LeanInfer.Host
