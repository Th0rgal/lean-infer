import LeanInfer.Host.OdirectFfi

/-!
# Host FastRPC session

`openCdsp` loads `libcdsprpc.so` (bare name) and opens an unsigned-PD handle. On a host without
that library every call returns `IO.userError "libcdsprpc.so unavailable"` and does not crash.
-/

namespace LeanInfer.Host

/-- Open FastRPC handle. Opaque to Lean: only the C shim interprets it. -/
structure CdspHandle where
  h64 : UInt64
  deriving Repr, Inhabited

/-- Method 0 receipt: eight little-endian `UInt32` words. -/
structure CdspProbeReceipt where
  magic : UInt32
  arch : UInt32
  hvxUnits : UInt32
  vtcmOk : UInt32
  dmaCalls : UInt32
  hmxCalls : UInt32
  hvxCalls : UInt32
  rcSum : UInt32
  deriving Repr, Inhabited, DecidableEq

/-- Read one little-endian `UInt32` at byte `off`. -/
def probeWord (buf : ByteArray) (off : Nat) : Option UInt32 :=
  if off + 4 ≤ buf.size then
    let b0 := (buf.get! off).toUInt32
    let b1 := (buf.get! (off + 1)).toUInt32 <<< 8
    let b2 := (buf.get! (off + 2)).toUInt32 <<< 16
    let b3 := (buf.get! (off + 3)).toUInt32 <<< 24
    some (b0 ||| b1 ||| b2 ||| b3)
  else
    none

/-- Decode a 32-byte Method 0 receipt. -/
def CdspProbeReceipt.ofBytes? (buf : ByteArray) : Option CdspProbeReceipt := do
  if buf.size != 32 then failure
  return {
    magic := (← probeWord buf 0), arch := (← probeWord buf 4),
    hvxUnits := (← probeWord buf 8), vtcmOk := (← probeWord buf 12),
    dmaCalls := (← probeWord buf 16), hmxCalls := (← probeWord buf 20),
    hvxCalls := (← probeWord buf 24), rcSum := (← probeWord buf 28) }

/-- Open `uri`. An empty URI is rejected before `dlopen`. -/
def openCdsp (uri : String) : IO CdspHandle := do
  if uri.isEmpty then
    throw (IO.userError "empty CDSP URI")
  return { h64 := ← cdspOpen uri }

/-- Method 0 probe. -/
def probeCdsp (h : CdspHandle) : IO CdspProbeReceipt := do
  let buf ← cdspProbe h.h64
  match CdspProbeReceipt.ofBytes? buf with
  | some r => return r
  | none => throw (IO.userError "CDSP probe receipt is not 32 bytes")

/-- Method 1 GEMV. `rows` must be a positive multiple of 64 and at most 65536. -/
def gemvCdsp (h : CdspHandle) (fmt rows cols hadBlock : UInt32) (w x : ByteArray) : IO ByteArray := do
  if rows == 0 || rows > 65536 || rows &&& 63 != 0 then
    throw (IO.userError "gemv rows rejected")
  cdspGemv h.h64 fmt rows cols hadBlock w x

/-- Close `h`. -/
def closeCdsp (h : CdspHandle) : IO Unit :=
  cdspClose h.h64

end LeanInfer.Host
