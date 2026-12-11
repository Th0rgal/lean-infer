import LeanInfer.Contracts.PrefixCache
import LeanInfer.Host.OdirectFfi

/-!
# 4 KB UFS prefix cache

A prefix cache is one file of `capacityBytes`, a multiple of 4096. Entries are stored only when
`PrefixCacheLayout` accepts them: `offsetBytes` and `byteLen` are multiples of 4096, the span
fits, and it does not overlap an entry already stored. Create, write and read all go through the
`O_DIRECT` shim (`odirectOpenRw`, `odirectPwrite`, `odirectPread`): `create` writes zeroed 4 KB
pages with `pwrite`, and `writeEntry` writes `data` in place at `e.offsetBytes`. No `FILE*` and
no `IO.FS.Handle`, so a read is never followed by a write on the same stdio stream.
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

/-- Write `page` at offsets `0, page.size, …` for `pages` pages. `page.size` is 4096. -/
private def writeZeroPages (fd : UInt32) (page : ByteArray) : Nat → IO Unit
  | 0 => pure ()
  | n + 1 => do
    odirectPwrite fd ((n * page.size).toUInt64) page
    writeZeroPages fd page n

/-- Create `path` as `capacityBytes` zero bytes, written 4 KB at a time through `O_DIRECT`
    `pwrite` (no `Array.replicate` of the whole file, no page-cache fill). `capacityBytes` must be
    a positive multiple of 4096. -/
def PrefixCacheStore.create (path : System.FilePath) (capacityBytes : Nat) : IO PrefixCacheStore := do
  if capacityBytes == 0 || capacityBytes % prefixPageBytes != 0 then
    throw (prefixCacheError s!"capacity {capacityBytes} is not a positive multiple of 4096")
  let fd ← odirectOpenRw path.toString
  try
    writeZeroPages fd zeroPage (capacityBytes / prefixPageBytes)
  catch e =>
    try odirectClose fd catch _ => pure ()
    throw e
  return { path := path, fd := fd, layout := { capacityBytes := capacityBytes, entries := [] } }

def PrefixCacheStore.close (st : PrefixCacheStore) : IO Unit :=
  odirectClose st.fd

/-- `true` iff `data.size` equals `e.byteLen` and adding `e` keeps the layout valid. -/
def PrefixCacheStore.accepts (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) : Bool :=
  data.size == e.byteLen &&
    ({ st.layout with entries := st.layout.entries ++ [e] }).validBool

/-- Append `e` and write its pages in place at `e.offsetBytes` with `odirectPwrite`. Refuses an
    entry the layout contract rejects, whose byte length does not match `data`, or whose file is
    not exactly `capacityBytes`. Does not read the file into RAM and does not truncate it. -/
def PrefixCacheStore.writeEntry (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) :
    IO PrefixCacheStore := do
  if !st.accepts e data then
    throw (prefixCacheError "entry rejected (alignment, overlap, bounds, or length)")
  let fileBytes ← odirectSize st.fd
  if fileBytes != st.layout.capacityBytes.toUInt64 then
    throw (prefixCacheError s!"file is {fileBytes.toNat} bytes, layout capacity is {st.layout.capacityBytes}")
  odirectPwrite st.fd e.offsetBytes.toUInt64 data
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
