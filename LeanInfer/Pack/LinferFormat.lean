import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.VaBanks

/-!
# `LeanInfer.Pack.LinferFormat` — Clean-Slate `.linfer` v2 Binary Container & Validator

Zero-GGUF hardware-native container format designed directly around:
- 4096-byte UFS 4.0 / `O_DIRECT` page-aligned virtual-address banks (`< 2^31` signed-`i32`-safe on 32-bit CDSP),
- 128-byte HVX-aligned `64 x 64` 4-tile HMX super-tiles (`1152 / 1664 / 2176 / 4224 B` with `128 B` of binary16 group-64 scales; the Lean contracts model these scales as exact `Int`, see `TRUSTED.md`)
  and 128-byte-aligned `BF16` / `F32` small norm/router/conv parameters,
- Reflected IEEE 802.3 CRC-32 integrity on header (`[0, 56)`), directory (`[64, dirEnd)`), and every tensor payload.

Binary layout (little-endian):
- `[0, 64)`: Fixed 64-byte Header:
  * `[0..4)`   `magicLo   = 0x4E41454C` (`"LEAN"`)
  * `[4..8)`   `magicHi   = 0x52464E49` (`"INFR"`)
  * `[8..12)`  `version   = 2`
  * `[12..16)` `flags     : UInt32`
  * `[16..20)` `numBanks  : UInt32`
  * `[20..24)` `numTensors: UInt32`
  * `[24..32)` `dataOffset: UInt64` (4096-byte aligned, `>= 64 + 32*numBanks + 128*numTensors`)
  * `[32..56)` `reserved  = 0` (`24 B` zero-filled; decoder fails closed if non-zero)
  * `[56..60)` `headerCrc32` over `[0, 56)`
  * `[60..64)` `dirCrc32`    over `[64, 64 + 32*numBanks + 128*numTensors)`
- `[64, 64 + 32*numBanks)`: Bank Table (`32 B` per `VaBank`):
  * `[0..4)`   `bankId         : UInt32`
  * `[4..8)`   `residencyTag   : UInt32` (`0` = `pinnedRpcmem`, `1` = `pagedOdirectRing`; fails closed on `> 1`)
  * `[8..12)`  `firstLayer     : UInt32`
  * `[12..16)` `lastLayer      : UInt32`
  * `[16..24)` `hostFileOffset : UInt64`
  * `[24..32)` `totalBytes     : UInt64`
- `[64 + 32*numBanks, 64 + 32*numBanks + 128*numTensors)`: Tensor Table (`128 B` per `LinferTensorEntry`):
  * `[0..64)`   `name` (UTF-8 ASCII, `1..64` bytes, zero-padded on the right; no embedded NUL before end)
  * `[64..68)`  `layerIdx     : UInt32`
  * `[68..70)`  `quantFmtTag  : UInt16` (`0..6`)
  * `[70..72)`  `reserved16   : UInt16` (`0`)
  * `[72..76)`  `hadBlock     : UInt32` (`0` when unrotated; power-of-two `>= 64` dividing `cols` when rotated)
  * `[76..80)`  `rows         : UInt32` (true logical shape; tiled payloads are zero-padded to `64`)
  * `[80..84)`  `cols         : UInt32` (true logical shape; tiled payloads are zero-padded to `64`)
  * `[84..88)`  `bankId       : UInt32`
  * `[88..96)`  `inBankOffset : UInt64` (128-byte aligned)
  * `[96..104)` `byteLen      : UInt64` (`== fmt.tiledBytes rows cols`)
  * `[104..108)` `payloadCrc32: UInt32`
  * `[108..128)` `reservedTail = 0` (`20 B` zero-filled)
-/

namespace LeanInfer.Pack

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner

def linferMagicLo : UInt32 := 0x4E41454C   -- "LEAN" LE
def linferMagicHi : UInt32 := 0x52464E49   -- "INFR" LE
def linferVersion : UInt32 := 2
def linferHeaderBytes : Nat := 64
def linferBankRecordBytes : Nat := 32
def linferTensorRecordBytes : Nat := 128
def linferMaxNameBytes : Nat := 64

/-- Map `QuantFormat` to its canonical 16-bit `.linfer` tag (`0..6`). -/
def quantFormatToTag : QuantFormat → Nat
  | .hq2Had   => 0
  | .hq3Had   => 1
  | .hq4Tile  => 2
  | .hq8Tile  => 3
  | .hqPage4K => 4
  | .bf16     => 5
  | .f32      => 6

/-- Fail-closed inverse of `quantFormatToTag`. -/
def quantFormatOfTag? : Nat → Option QuantFormat
  | 0 => some .hq2Had
  | 1 => some .hq3Had
  | 2 => some .hq4Tile
  | 3 => some .hq8Tile
  | 4 => some .hqPage4K
  | 5 => some .bf16
  | 6 => some .f32
  | _ => none

/-- Map `BankResidency` to its canonical `.linfer` wire tag (`0..1`). -/
def bankResidencyToTag : BankResidency → Nat
  | .pinnedRpcmem     => 0
  | .pagedOdirectRing => 1

/-- Fail-closed inverse of `bankResidencyToTag`. -/
def bankResidencyOfTag? : Nat → Option BankResidency
  | 0 => some .pinnedRpcmem
  | 1 => some .pagedOdirectRing
  | _ => none

def isHadamardRotatedQuant : QuantFormat → Bool
  | .hq2Had | .hq3Had => true
  | _ => false

/-- 4-bit `HQ4` super-tiles allow either unrotated (`hadBlock = 0`) or explicit power-of-two
    Walsh-Hadamard rotation (`hadBlock ≥ 64`, `hadBlock ∣ cols`) to spread RMSNorm channel outliers
    across dense projections without changing byte size. -/
def allowsOptionalHadamardQuant : QuantFormat → Bool
  | .hq4Tile => true
  | _ => false

/-- Bitwise reflected IEEE 802.3 CRC-32 (polynomial `0xEDB88320`) over `bytes[lo, hi)`. -/
def crc32Slice (bytes : ByteArray) (lo hi : Nat) : UInt32 := Id.run do
  let stop := min hi bytes.size
  let mut c : UInt32 := 0xFFFFFFFF
  for i in [lo:stop] do
    c := c ^^^ (bytes.get! i).toUInt32
    for _ in [0:8] do
      c := if c &&& 1 != 0 then (c >>> 1) ^^^ 0xEDB88320 else c >>> 1
  return c ^^^ 0xFFFFFFFF

/-- Little-endian binary codec helpers. -/
def writeU16LE (b : ByteArray) (off : Nat) (v : UInt16) : ByteArray :=
  (b.set! off v.toUInt8).set! (off + 1) (v >>> 8).toUInt8

def readU16LE (b : ByteArray) (off : Nat) : UInt16 :=
  (b.get! off).toUInt16 ||| ((b.get! (off + 1)).toUInt16 <<< 8)

def writeU32LE (b : ByteArray) (off : Nat) (v : UInt32) : ByteArray :=
  let b := writeU16LE b off v.toUInt16
  writeU16LE b (off + 2) (v >>> 16).toUInt16

def readU32LE (b : ByteArray) (off : Nat) : UInt32 :=
  (readU16LE b off).toUInt32 ||| ((readU16LE b (off + 2)).toUInt32 <<< 16)

def writeU64LE (b : ByteArray) (off : Nat) (v : UInt64) : ByteArray :=
  let b := writeU32LE b off v.toUInt32
  writeU32LE b (off + 4) (v >>> 32).toUInt32

def readU64LE (b : ByteArray) (off : Nat) : UInt64 :=
  (readU32LE b off).toUInt64 ||| ((readU32LE b (off + 4)).toUInt64 <<< 32)

def allZeroSlice (b : ByteArray) (lo hi : Nat) : Bool := Id.run do
  if hi > b.size then return false
  for i in [lo:hi] do
    if b.get! i != 0 then return false
  return true

/-- One tensor record inside the `.linfer` Tensor Directory. -/
structure LinferTensorEntry where
  name         : String
  layerIdx     : Nat
  fmt          : QuantFormat
  hadBlock     : Nat
  rows         : Nat
  cols         : Nat
  bankId       : Nat
  inBankOffset : Nat
  byteLen      : Nat
  payloadCrc32 : UInt32
  deriving Repr, DecidableEq, Inhabited

/-- Complete parsed `.linfer` container directory (header metadata + VA banks + tensor table). -/
structure LinferManifest where
  flags      : UInt32 := 0
  dataOffset : Nat
  banks      : List VaBank
  tensors    : List LinferTensorEntry
  deriving Repr, DecidableEq, Inhabited

namespace LinferManifest

def directoryEndOffset (m : LinferManifest) : Nat :=
  linferHeaderBytes + m.banks.length * linferBankRecordBytes + m.tensors.length * linferTensorRecordBytes

end LinferManifest

/-- Executable boolean check for duplicate-free list of `Nat`s. -/
def nodupNatBool : List Nat → Bool
  | [] => true
  | x :: xs => !xs.contains x && nodupNatBool xs

/-- Executable boolean check for duplicate-free list of `String`s. -/
def nodupStringBool : List String → Bool
  | [] => true
  | x :: xs => !xs.contains x && nodupStringBool xs

/-- Executable pairwise check on a list. -/
def pairwiseBool {α : Type} (r : α → α → Bool) : List α → Bool
  | [] => true
  | x :: xs => xs.all (r x) && pairwiseBool r xs

def banksDisjointBool (b1 b2 : VaBank) : Bool :=
  decide (b1.hostFileOffset + b1.totalBytes ≤ b2.hostFileOffset ∨
          b2.hostFileOffset + b2.totalBytes ≤ b1.hostFileOffset)

def tensorEntriesDisjointBool (t1 t2 : LinferTensorEntry) : Bool :=
  if t1.bankId == t2.bankId then
    decide (t1.inBankOffset + t1.byteLen ≤ t2.inBankOffset ∨
            t2.inBankOffset + t2.byteLen ≤ t1.inBankOffset)
  else
    true

def validTensorNameBool (s : String) : Bool :=
  let utf8 := s.toUTF8
  decide (0 < utf8.size ∧ utf8.size ≤ linferMaxNameBytes) &&
  !(List.range utf8.size).any (fun i => utf8.get! i == 0)

def validTensorEntryForTargetBool (target : TargetProfile) (banks : List VaBank) (t : LinferTensorEntry) : Bool :=
  validTensorNameBool t.name &&
  decide (0 < t.rows) &&
  decide (0 < t.cols) &&
  decide (t.byteLen == t.fmt.tiledBytes t.rows t.cols) &&
  decide (0 < t.byteLen) &&
  (if isHadamardRotatedQuant t.fmt then
     ModelArchSpec.isPowerOfTwo t.hadBlock && decide (64 ≤ t.hadBlock ∧ t.cols % t.hadBlock == 0)
   else if allowsOptionalHadamardQuant t.fmt then
     decide (t.hadBlock == 0) ||
       (ModelArchSpec.isPowerOfTwo t.hadBlock && decide (64 ≤ t.hadBlock ∧ t.cols % t.hadBlock == 0))
   else
     decide (t.hadBlock == 0)) &&
  decide (t.inBankOffset % target.tileAlignBytes == 0) &&
  banks.any (fun b => b.bankId == t.bankId && decide (t.inBankOffset + t.byteLen ≤ b.totalBytes))

def validBankForTargetBool (target : TargetProfile) (dataOffset : Nat) (b : VaBank) : Bool :=
  decide (dataOffset ≤ b.hostFileOffset) &&
  decide (0 < b.totalBytes) &&
  decide (b.firstLayer ≤ b.lastLayer) &&
  decide (b.hostFileOffset % target.directIoPageBytes == 0) &&
  decide (b.totalBytes % target.directIoPageBytes == 0) &&
  decide (b.totalBytes ≤ target.vaWindowBytes) &&
  (if target.pointerBits ≤ 32 then decide (b.totalBytes ≤ 2147483647) else true)

/-- Executable boolean validator of a `.linfer` directory against a target profile. It decides
    `LeanInfer.Contracts.LinferManifestSound` exactly (`LeanInfer.Proofs.linferValidatorExact_holds`). -/
def checkLinferManifestBool (target : TargetProfile) (m : LinferManifest) : Bool :=
  decide (0 < target.tileAlignBytes) &&
  decide (0 < target.directIoPageBytes) &&
  decide (m.directoryEndOffset ≤ m.dataOffset) &&
  decide (m.dataOffset % target.directIoPageBytes == 0) &&
  nodupNatBool (m.banks.map (·.bankId)) &&
  nodupStringBool (m.tensors.map (·.name)) &&
  pairwiseBool banksDisjointBool m.banks &&
  decide (sumPinnedBankBytes m.banks ≤ target.maxPinnedRpcmemBytes) &&
  m.banks.all (validBankForTargetBool target m.dataOffset) &&
  pairwiseBool tensorEntriesDisjointBool m.tensors &&
  m.tensors.all (validTensorEntryForTargetBool target m.banks)

/-- Encode a validated `.linfer` v2 header + bank directory + tensor directory into `m.dataOffset` bytes.
    Fails closed if dimensions exceed 32-bit/64-bit wire fields or `dataOffset` cannot hold the directory. -/
def encodeLinferDirectory? (m : LinferManifest) : Option ByteArray := do
  let u32Max := UInt32.size - 1
  let dirEnd := m.directoryEndOffset
  if dirEnd > m.dataOffset || m.dataOffset == 0 || m.dataOffset % 4096 != 0 then none
  if m.banks.length > u32Max || m.tensors.length > u32Max then none
  for b in m.banks do
    if b.bankId > u32Max || b.firstLayer > u32Max || b.lastLayer > u32Max then none
  for t in m.tensors do
    if !validTensorNameBool t.name then none
    if t.layerIdx > u32Max || t.hadBlock > u32Max || t.rows > u32Max || t.cols > u32Max || t.bankId > u32Max then none
  return Id.run do
    let mut buf := ByteArray.mk (Array.replicate m.dataOffset (0 : UInt8))
    buf := writeU32LE buf 0 linferMagicLo
    buf := writeU32LE buf 4 linferMagicHi
    buf := writeU32LE buf 8 linferVersion
    buf := writeU32LE buf 12 m.flags
    buf := writeU32LE buf 16 (UInt32.ofNat m.banks.length)
    buf := writeU32LE buf 20 (UInt32.ofNat m.tensors.length)
    buf := writeU64LE buf 24 (UInt64.ofNat m.dataOffset)
    let mut off := linferHeaderBytes
    for b in m.banks do
      buf := writeU32LE buf off (UInt32.ofNat b.bankId)
      buf := writeU32LE buf (off + 4) (UInt32.ofNat (bankResidencyToTag b.residency))
      buf := writeU32LE buf (off + 8) (UInt32.ofNat b.firstLayer)
      buf := writeU32LE buf (off + 12) (UInt32.ofNat b.lastLayer)
      buf := writeU64LE buf (off + 16) (UInt64.ofNat b.hostFileOffset)
      buf := writeU64LE buf (off + 24) (UInt64.ofNat b.totalBytes)
      off := off + linferBankRecordBytes
    for t in m.tensors do
      let nameBytes := t.name.toUTF8
      for i in [0:nameBytes.size] do
        buf := buf.set! (off + i) (nameBytes.get! i)
      buf := writeU32LE buf (off + 64) (UInt32.ofNat t.layerIdx)
      buf := writeU16LE buf (off + 68) (UInt16.ofNat (quantFormatToTag t.fmt))
      buf := writeU16LE buf (off + 70) 0
      buf := writeU32LE buf (off + 72) (UInt32.ofNat t.hadBlock)
      buf := writeU32LE buf (off + 76) (UInt32.ofNat t.rows)
      buf := writeU32LE buf (off + 80) (UInt32.ofNat t.cols)
      buf := writeU32LE buf (off + 84) (UInt32.ofNat t.bankId)
      buf := writeU64LE buf (off + 88) (UInt64.ofNat t.inBankOffset)
      buf := writeU64LE buf (off + 96) (UInt64.ofNat t.byteLen)
      buf := writeU32LE buf (off + 104) t.payloadCrc32
      off := off + linferTensorRecordBytes
    let hCrc := crc32Slice buf 0 56
    let dCrc := crc32Slice buf linferHeaderBytes dirEnd
    buf := writeU32LE buf 56 hCrc
    buf := writeU32LE buf 60 dCrc
    return buf

/-- Decode NUL-right-padded UTF-8 name field (`[off, off + 64)`), rejecting empty names,
    non-zero bytes after the first NUL, or invalid UTF-8 sequences. -/
private def decodePaddedName64? (buf : ByteArray) (off : Nat) : Option String :=
  if off + linferMaxNameBytes > buf.size then
    none
  else
    let scan : Option Nat := Id.run do
      let mut endIdx := linferMaxNameBytes
      let mut seenNul := false
      for i in [0:linferMaxNameBytes] do
        let byte := buf.get! (off + i)
        if byte == 0 then
          if !seenNul then
            endIdx := i
            seenNul := true
        else if seenNul then
          -- Reject garbage bytes after the NUL terminator
          return none
      return some endIdx
    match scan with
    | none => none
    | some endIdx =>
      if endIdx == 0 then none
      else String.fromUTF8? (buf.extract off (off + endIdx))

/-- Fail-closed `.linfer` v2 binary directory parser & `TargetProfile` validator. -/
def decodeAndValidateLinferDirectory? (target : TargetProfile) (buf : ByteArray) : Option LinferManifest := do
  if buf.size < linferHeaderBytes then none
  if readU32LE buf 0 != linferMagicLo || readU32LE buf 4 != linferMagicHi then none
  if readU32LE buf 8 != linferVersion then none
  if !allZeroSlice buf 32 56 then none
  let expectedHeaderCrc := readU32LE buf 56
  if crc32Slice buf 0 56 != expectedHeaderCrc then none
  let flags := readU32LE buf 12
  let numBanks := (readU32LE buf 16).toNat
  let numTensors := (readU32LE buf 20).toNat
  let dataOffset := (readU64LE buf 24).toNat
  let dirEnd := linferHeaderBytes + numBanks * linferBankRecordBytes + numTensors * linferTensorRecordBytes
  if dirEnd > dataOffset || buf.size < dataOffset then none
  if !allZeroSlice buf dirEnd dataOffset then none
  let expectedDirCrc := readU32LE buf 60
  if crc32Slice buf linferHeaderBytes dirEnd != expectedDirCrc then none
  let mut banks : List VaBank := []
  for bi in [0:numBanks] do
    let off := linferHeaderBytes + bi * linferBankRecordBytes
    let bankId := (readU32LE buf off).toNat
    let residency ← bankResidencyOfTag? (readU32LE buf (off + 4)).toNat
    let firstLayer := (readU32LE buf (off + 8)).toNat
    let lastLayer := (readU32LE buf (off + 12)).toNat
    let hostOff := (readU64LE buf (off + 16)).toNat
    let total := (readU64LE buf (off + 24)).toNat
    banks := banks ++ [{
      bankId := bankId
      firstLayer := firstLayer
      lastLayer := lastLayer
      hostFileOffset := hostOff
      totalBytes := total
      residency := residency
    }]
  let tensorBase := linferHeaderBytes + numBanks * linferBankRecordBytes
  let mut tensors : List LinferTensorEntry := []
  for ti in [0:numTensors] do
    let off := tensorBase + ti * linferTensorRecordBytes
    let name ← decodePaddedName64? buf off
    let layerIdx := (readU32LE buf (off + 64)).toNat
    let fmtTag := (readU16LE buf (off + 68)).toNat
    if readU16LE buf (off + 70) != 0 then none
    let fmt ← quantFormatOfTag? fmtTag
    let hadBlock := (readU32LE buf (off + 72)).toNat
    let rows := (readU32LE buf (off + 76)).toNat
    let cols := (readU32LE buf (off + 80)).toNat
    let bankId := (readU32LE buf (off + 84)).toNat
    let inBankOff := (readU64LE buf (off + 88)).toNat
    let byteLen := (readU64LE buf (off + 96)).toNat
    let payloadCrc := readU32LE buf (off + 104)
    if !allZeroSlice buf (off + 108) (off + 128) then none
    tensors := tensors ++ [{
      name := name
      layerIdx := layerIdx
      fmt := fmt
      hadBlock := hadBlock
      rows := rows
      cols := cols
      bankId := bankId
      inBankOffset := inBankOff
      byteLen := byteLen
      payloadCrc32 := payloadCrc
    }]
  let manifest : LinferManifest := {
    flags := flags
    dataOffset := dataOffset
    banks := banks
    tensors := tensors
  }
  if checkLinferManifestBool target manifest then
    some manifest
  else
    none

/-- Verify every tensor's actual payload bytes in a full `.linfer` file against `payloadCrc32`
    and bank file boundaries. -/
def verifyLinferPayloadsBool (m : LinferManifest) (fullFile : ByteArray) : Bool :=
  m.banks.all (fun b => decide (b.hostFileOffset + b.totalBytes ≤ fullFile.size)) &&
  m.tensors.all fun t =>
    match m.banks.find? (fun b => b.bankId == t.bankId) with
    | none => false
    | some b =>
      let lo := b.hostFileOffset + t.inBankOffset
      let hi := lo + t.byteLen
      decide (hi ≤ b.hostFileOffset + b.totalBytes ∧ hi ≤ fullFile.size) &&
      crc32Slice fullFile lo hi == t.payloadCrc32

end LeanInfer.Pack
