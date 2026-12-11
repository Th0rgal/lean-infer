import LeanInfer.Contracts.PrefixCache
import LeanInfer.Host.OdirectFfi

/-!
# 4 KB UFS prefix cache

A prefix cache is one file of `capacityBytes`, a multiple of 4096. Entries are stored only when
`PrefixCacheLayout` accepts them: `offsetBytes` and `byteLen` are multiples of 4096, the span
fits, and it does not overlap an entry already stored. Reads go through `odirectPread`. Writes
stage the pages with ordinary `IO.FS` (the `O_DIRECT` shim is read-only) and the following read
checks them with `O_DIRECT`.
-/

namespace LeanInfer.Host

open LeanInfer.Contracts

/-- Open prefix-cache file plus the entries accepted so far. -/
structure PrefixCacheStore where
  path : String
  fd : UInt32
  layout : PrefixCacheLayout

def prefixCacheError (msg : String) : IO.Error :=
  IO.userError s!"PrefixCache: {msg}"

/-- Create `path` filled with `capacityBytes` zero bytes and open it `O_DIRECT`. `capacityBytes`
    must be a positive multiple of 4096. -/
def PrefixCacheStore.create (path : String) (capacityBytes : Nat) : IO PrefixCacheStore := do
  if capacityBytes == 0 || capacityBytes % prefixPageBytes != 0 then
    throw (prefixCacheError s!"capacity {capacityBytes} is not a positive multiple of 4096")
  IO.FS.writeBinFile path (ByteArray.mk (Array.replicate capacityBytes 0))
  let fd ← odirectOpen path
  return { path := path, fd := fd, layout := { capacityBytes := capacityBytes, entries := [] } }

def PrefixCacheStore.close (st : PrefixCacheStore) : IO Unit :=
  odirectClose st.fd

/-- `true` iff `data.size` equals `e.byteLen` and adding `e` keeps the layout valid. -/
def PrefixCacheStore.accepts (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) : Bool :=
  data.size == e.byteLen &&
    ({ st.layout with entries := st.layout.entries ++ [e] }).validBool

/-- Append `e` and write its pages. Refuses an entry the layout contract rejects, or whose byte
    length does not match `data`. -/
def PrefixCacheStore.writeEntry (st : PrefixCacheStore) (e : PrefixCacheEntry) (data : ByteArray) :
    IO PrefixCacheStore := do
  if !st.accepts e data then
    throw (prefixCacheError "entry rejected (alignment, overlap, bounds, or length)")
  let img ← IO.FS.readBinFile st.path
  let mut out := ByteArray.empty
  out := out.append (img.extract 0 e.offsetBytes)
  out := out.append data
  out := out.append (img.extract (e.offsetBytes + e.byteLen) img.size)
  IO.FS.writeBinFile st.path out
  return { st with layout := { st.layout with entries := st.layout.entries ++ [e] } }

/-- Read `e.byteLen` bytes at `e.offsetBytes` through `O_DIRECT`. -/
def PrefixCacheStore.readEntry (st : PrefixCacheStore) (e : PrefixCacheEntry) : IO ByteArray := do
  if !e.alignedBool st.layout.capacityBytes then
    throw (prefixCacheError "read of an unaligned entry")
  odirectPread st.fd e.offsetBytes.toUInt64 e.byteLen.toUSize

/-- Longest stored token prefix of `query`, or `none`. -/
def PrefixCacheStore.lookup (st : PrefixCacheStore) (queryHash : Nat) (query : List Nat) :
    Option PrefixCacheEntry :=
  lookupPrefix st.layout queryHash query

/-- FNV-1a 64 of the token list, returned as `Nat`. -/
def prefixHashOf (tokens : List Nat) : Nat :=
  let rec go (acc : UInt64) : List Nat → UInt64
    | [] => acc
    | t :: ts =>
      go ((acc ^^^ t.toUInt64) * 0x100000001b3) ts
  (go 0xcbf29ce484222325 tokens).toNat

end LeanInfer.Host
