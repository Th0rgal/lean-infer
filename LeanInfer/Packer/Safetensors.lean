import LeanInfer.Pack.LinferFormat
import LeanInfer.Cpu.TileRef

/-!
# `LeanInfer.Packer.Safetensors` — fail-closed `safetensors` + importance-matrix readers

Offline packer input plumbing for Wave 2 (`BF16 + Hessian → .linfer`):

* `f32BitsToFloat` / `bf16ToFloat` — exact IEEE-754 binary32 / bfloat16 decode into `Float`.
* A minimal, dependency-free JSON reader (`JVal`) restricted to what `safetensors` headers
  contain. It is fail-closed by construction: non-integer number literals, duplicate object keys,
  surrogate `\u` escapes, unterminated strings, raw control characters, trailing content, and
  nesting deeper than `jsonMaxDepth` are all rejected.
* `parseSafetensorsIndex?` — validates the `8 B` LE header length, header UTF-8, every tensor's
  `dtype` / `shape` / `data_offsets`, `shape × dtype` byte-span equality, payload containment, and
  pairwise payload disjointness.
* `readSafetensorFloats?` — row-major decode of one tensor into `Float`s (`BF16`, `F16`, `F32`, `F64`).
* `parseImatrix` — llama.cpp-style importance-matrix reader.

## Epistemic status of the importance-matrix layout

The importance-matrix binary layout implemented here is
`u32 nEntries; nEntries × { u32 nameLen; nameLen B UTF-8 name; u32 ncall; u32 nval; nval × f32 LE }`
with exact-consumption validation (any trailing byte is rejected). This matches the `llama.cpp`
`imatrix` convention as recorded in `SPEC_CARDS/WAVE2_PACK_AND_SWIZZLE.md`; it has **not** yet been
validated against a real file because no Hessian artifact is currently reachable from this mission
(`dgx-spark` inventory found none). `parseImatrix` therefore reports the precise offset and observed
length on every rejection so the assumption can be reconciled against a real artifact without
guessing.
-/

namespace LeanInfer.Packer

open LeanInfer.Pack
open LeanInfer.Cpu

/-! ## IEEE-754 binary32 / bfloat16 decode -/

/-- Decode an IEEE-754 binary32 bit pattern into a `Float`, including subnormals, `±Inf`, and `NaN`. -/
def f32BitsToFloat (b : UInt32) : Float :=
  let sign : Float := if b &&& 0x80000000 != 0 then -1.0 else 1.0
  let ex : Nat := ((b >>> 23) &&& 0xFF).toNat
  let mant : Nat := (b &&& 0x7FFFFF).toNat
  if ex == 0 then
    sign * Float.scaleB (Float.ofNat mant) (-149)
  else if ex == 255 then
    if mant == 0 then sign * (1.0 / 0.0) else 0.0 / 0.0
  else
    sign * Float.scaleB (1.0 + Float.ofNat mant / 8388608.0) ((ex : Int) - 127)

/-- Decode bfloat16 (the high 16 bits of an IEEE-754 binary32) into a `Float`. -/
def bf16ToFloat (b : UInt16) : Float := f32BitsToFloat (b.toUInt32 <<< 16)

/-! ## Minimal fail-closed JSON reader -/

/-- JSON value restricted to what `safetensors` headers carry. Number literals are kept as raw
    text so integer/float distinction is decided by the caller instead of being silently rounded. -/
inductive JVal where
  | null
  | bool (b : Bool)
  | num (lit : String)
  | str (s : String)
  | arr (xs : Array JVal)
  | obj (kvs : Array (String × JVal))
  deriving Repr, Inhabited

namespace JVal

def intOf? : JVal → Option Int
  | .num lit => lit.toInt?
  | _ => none

def natOf? : JVal → Option Nat :=
  fun v => (intOf? v).bind (fun i => if i ≥ 0 then some i.toNat else none)

def strOf? : JVal → Option String
  | .str s => some s
  | _ => none

def arrOf? : JVal → Option (Array JVal)
  | .arr xs => some xs
  | _ => none

def field? (v : JVal) (k : String) : Option JVal :=
  match v with
  | .obj kvs => (kvs.find? (fun p => p.1 == k)).map (·.2)
  | _ => none

end JVal

/-- Maximum accepted JSON nesting depth (real `safetensors` headers nest 3 levels deep). -/
def jsonMaxDepth : Nat := 64

private def isJsonWs (c : Char) : Bool := c == ' ' || c == '\n' || c == '\t' || c == '\r'

private partial def skipWs (cs : Array Char) (i : Nat) : Nat :=
  if i < cs.size && isJsonWs cs[i]! then skipWs cs (i + 1) else i

private def hexDigitVal? (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

private def hexToNat? (s : String) : Option Nat := Id.run do
  let mut acc : Nat := 0
  for c in s.toList do
    match hexDigitVal? c with
    | none => return none
    | some d => acc := acc * 16 + d
  return some acc

private def litAt (cs : Array Char) (i : Nat) (lit : String) : Bool := Id.run do
  let mut k := i
  for c in lit.toList do
    if k ≥ cs.size || cs[k]! != c then return false
    k := k + 1
  return true

private partial def parseString (cs : Array Char) (i : Nat) (acc : List Char) :
    Except String (String × Nat) :=
  if i ≥ cs.size then
    .error "json: unterminated string"
  else
    let c := cs[i]!
    if c == '"' then
      .ok (String.ofList acc.reverse, i + 1)
    else if c == '\\' then
      if i + 1 ≥ cs.size then
        .error "json: dangling escape"
      else
        let e := cs[i + 1]!
        if e == '"' then parseString cs (i + 2) ('"' :: acc)
        else if e == '\\' then parseString cs (i + 2) ('\\' :: acc)
        else if e == '/' then parseString cs (i + 2) ('/' :: acc)
        else if e == 'b' then parseString cs (i + 2) (Char.ofNat 8 :: acc)
        else if e == 'f' then parseString cs (i + 2) (Char.ofNat 12 :: acc)
        else if e == 'n' then parseString cs (i + 2) ('\n' :: acc)
        else if e == 'r' then parseString cs (i + 2) ('\r' :: acc)
        else if e == 't' then parseString cs (i + 2) ('\t' :: acc)
        else if e == 'u' then
          if i + 6 > cs.size then
            .error "json: truncated \\u escape"
          else
            match hexToNat? (String.ofList (cs.extract (i + 2) (i + 6)).toList) with
            | none => .error "json: malformed \\u escape"
            | some code =>
              if 0xD800 ≤ code && code ≤ 0xDFFF then
                .error "json: surrogate \\u escape unsupported"
              else
                parseString cs (i + 6) (Char.ofNat code :: acc)
        else
          .error "json: unsupported escape"
    else if c.toNat < 0x20 then
      .error "json: raw control character in string"
    else
      parseString cs (i + 1) (c :: acc)

private def parseNumber (cs : Array Char) (i : Nat) : Except String (JVal × Nat) := Id.run do
  let start := i
  let i1 := if i < cs.size && cs[i]! == '-' then i + 1 else i
  let mut j := i1
  while j < cs.size && cs[j]!.isDigit do
    j := j + 1
  if j == i1 then
    return .error "json: expected number"
  if j < cs.size && (cs[j]! == '.' || cs[j]! == 'e' || cs[j]! == 'E') then
    return .error "json: non-integer number literal unsupported"
  return .ok (.num (String.ofList (cs.extract start j).toList), j)

mutual

private partial def parseValue (cs : Array Char) (i : Nat) (depth : Nat) :
    Except String (JVal × Nat) :=
  if depth > jsonMaxDepth then
    .error "json: nesting depth limit exceeded"
  else
    let i := skipWs cs i
    if i ≥ cs.size then
      .error "json: unexpected end of input"
    else
      let c := cs[i]!
      if c == '{' then
        parseObjectMembers cs (i + 1) depth #[]
      else if c == '[' then
        parseArrayElems cs (i + 1) depth #[]
      else if c == '"' then
        match parseString cs (i + 1) [] with
        | .ok (s, j) => .ok (.str s, j)
        | .error e => .error e
      else if litAt cs i "true" then
        .ok (.bool true, i + 4)
      else if litAt cs i "false" then
        .ok (.bool false, i + 5)
      else if litAt cs i "null" then
        .ok (.null, i + 4)
      else
        parseNumber cs i

private partial def parseObjectMembers (cs : Array Char) (i : Nat) (depth : Nat)
    (acc : Array (String × JVal)) : Except String (JVal × Nat) :=
  let i := skipWs cs i
  if i ≥ cs.size then
    .error "json: unterminated object"
  else if cs[i]! == '}' then
    .ok (.obj acc, i + 1)
  else if cs[i]! != '"' then
    .error "json: expected string key"
  else
    match parseString cs (i + 1) [] with
    | .error e => .error e
    | .ok (k, j) =>
      if acc.any (fun p => p.1 == k) then
        .error s!"json: duplicate object key `{k}`"
      else
        let j := skipWs cs j
        if j ≥ cs.size || cs[j]! != ':' then
          .error "json: expected `:`"
        else
          match parseValue cs (j + 1) (depth + 1) with
          | .error e => .error e
          | .ok (v, m) =>
            let m := skipWs cs m
            if m ≥ cs.size then
              .error "json: unterminated object"
            else if cs[m]! == ',' then
              parseObjectMembers cs (m + 1) depth (acc.push (k, v))
            else if cs[m]! == '}' then
              .ok (.obj (acc.push (k, v)), m + 1)
            else
              .error "json: expected `,` or `}`"

private partial def parseArrayElems (cs : Array Char) (i : Nat) (depth : Nat)
    (acc : Array JVal) : Except String (JVal × Nat) :=
  let i := skipWs cs i
  if i ≥ cs.size then
    .error "json: unterminated array"
  else if cs[i]! == ']' then
    .ok (.arr acc, i + 1)
  else
    match parseValue cs i (depth + 1) with
    | .error e => .error e
    | .ok (v, m) =>
      let m := skipWs cs m
      if m ≥ cs.size then
        .error "json: unterminated array"
      else if cs[m]! == ',' then
        parseArrayElems cs (m + 1) depth (acc.push v)
      else if cs[m]! == ']' then
        .ok (.arr (acc.push v), m + 1)
      else
        .error "json: expected `,` or `]`"

end

/-- Parse a complete JSON document, rejecting trailing content. -/
def parseJson (s : String) : Except String JVal :=
  let cs := s.toList.toArray
  match parseValue cs 0 0 with
  | .error e => .error e
  | .ok (v, j) =>
    let j := skipWs cs j
    if j == cs.size then .ok v else .error "json: trailing content after value"

/-! ## `safetensors` index + tensor decode -/

/-- One validated `safetensors` tensor directory entry. -/
structure SafetensorInfo where
  name      : String
  dtype     : String
  shape     : Array Nat
  dataBegin : Nat
  dataEnd   : Nat
  deriving Repr, Inhabited

/-- Accepted `safetensors` dtype byte widths. -/
def dtypeByteWidth? (d : String) : Option Nat :=
  if d == "BF16" || d == "F16" || d == "I16" || d == "U16" then some 2
  else if d == "F32" || d == "I32" || d == "U32" then some 4
  else if d == "F64" || d == "I64" || d == "U64" then some 8
  else if d == "I8" || d == "U8" || d == "BOOL" then some 1
  else none

/-- Decode one little-endian float element of `dtype` at byte offset `off` (`BF16`, `F16`, `F32`, `F64`). -/
def decodeFloatAt? (dtype : String) (buf : ByteArray) (off : Nat) : Option Float :=
  if dtype == "BF16" then some (bf16ToFloat (readU16LE buf off))
  else if dtype == "F16" then some (fp16ToFloat (readU16LE buf off))
  else if dtype == "F32" then some (f32BitsToFloat (readU32LE buf off))
  else if dtype == "F64" then some (Float.ofBits (readU64LE buf off))
  else none

/-- Hard cap on the JSON header size (`safetensors` headers stay far below this). -/
def safetensorsMaxHeaderBytes : Nat := 268435456

/-- Parse and validate a `safetensors` file header.
    Returns the tensor directory (excluding `__metadata__`) and the absolute byte offset of the
    tensor data buffer. Fails closed on any structural, sizing, containment, or overlap violation. -/
def parseSafetensorsIndex? (buf : ByteArray) : Except String (Array SafetensorInfo × Nat) := do
  if buf.size < 8 then
    .error "safetensors: file shorter than the 8-byte header length"
  let n := (readU64LE buf 0).toNat
  if n == 0 then
    .error "safetensors: empty JSON header"
  if n > safetensorsMaxHeaderBytes then
    .error s!"safetensors: JSON header of {n} bytes exceeds the {safetensorsMaxHeaderBytes}-byte cap"
  if 8 + n > buf.size then
    .error s!"safetensors: JSON header of {n} bytes truncated (file is {buf.size} bytes)"
  let dataStart := 8 + n
  let hdrStr ←
    match String.fromUTF8? (buf.extract 8 dataStart) with
    | some s => .ok s
    | none => .error "safetensors: JSON header is not valid UTF-8"
  let jv ← parseJson hdrStr
  let kvs ←
    match jv with
    | .obj kvs => .ok kvs
    | _ => .error "safetensors: header is not a JSON object"
  let infos ← kvs.foldlM (init := #[]) fun acc (k, v) => do
    if k == "__metadata__" then
      .ok acc
    else do
      let dtype ←
        match ((JVal.field? v "dtype").bind JVal.strOf?) with
        | some d => .ok d
        | none => .error s!"safetensors: tensor `{k}` has no string `dtype`"
      let shape ←
        match ((JVal.field? v "shape").bind JVal.arrOf?) with
        | some xs =>
          match xs.mapM JVal.natOf? with
          | some ss => .ok ss
          | none => .error s!"safetensors: tensor `{k}` has a non-integer `shape`"
        | none => .error s!"safetensors: tensor `{k}` has no `shape` array"
      let (b, e) ←
        match ((JVal.field? v "data_offsets").bind JVal.arrOf?) with
        | some #[b, e] =>
          match JVal.natOf? b, JVal.natOf? e with
          | some bi, some ei =>
            if ei ≥ bi then .ok (bi, ei)
            else .error s!"safetensors: tensor `{k}` has descending `data_offsets`"
          | _, _ => .error s!"safetensors: tensor `{k}` has non-integer `data_offsets`"
        | _ => .error s!"safetensors: tensor `{k}` `data_offsets` must be a 2-element array"
      let width ←
        match dtypeByteWidth? dtype with
        | some w => .ok w
        | none => .error s!"safetensors: tensor `{k}` has unsupported dtype `{dtype}`"
      let count := shape.foldl (fun acc d => acc * d) 1
      if e - b != count * width then
        .error s!"safetensors: tensor `{k}` spans {e - b} B but shape×dtype is {count * width} B"
      if dataStart + e > buf.size then
        .error s!"safetensors: tensor `{k}` payload ends at {dataStart + e} B beyond the {buf.size}-byte file"
      .ok (acc.push { name := k, dtype := dtype, shape := shape, dataBegin := b, dataEnd := e })
  if infos.isEmpty then
    .error "safetensors: header contains no tensors"
  let sorted := infos.qsort (fun a b => a.dataBegin < b.dataBegin)
  let disjoint := Id.run do
    let mut prev : Nat := 0
    let mut ok := true
    for t in sorted do
      if t.dataBegin < prev then ok := false
      prev := t.dataEnd
    return ok
  if !disjoint then
    .error "safetensors: overlapping tensor payloads"
  .ok (infos, dataStart)

/-- Decode one tensor row-major into `Float`s. Fails closed on dtype or span mismatch. -/
def readSafetensorFloats? (buf : ByteArray) (dataStart : Nat) (t : SafetensorInfo) :
    Option (Array Float) := Id.run do
  let width := (dtypeByteWidth? t.dtype).getD 0
  if width == 0 then return none
  let count := t.shape.foldl (fun acc d => acc * d) 1
  if count * width != t.dataEnd - t.dataBegin then return none
  if dataStart + t.dataEnd > buf.size then return none
  let mut out : Array Float := Array.mkEmpty count
  for i in [0:count] do
    match decodeFloatAt? t.dtype buf (dataStart + t.dataBegin + i * width) with
    | some v => out := out.push v
    | none => return none
  return some out

/-! ## Importance-matrix (`imatrix`) reader -/

/-- One importance-matrix entry: per-column accumulated `xᵀx` statistics for a named tensor. -/
structure ImatrixEntry where
  name   : String
  ncall  : Nat
  values : Array Float
  deriving Repr, Inhabited

/-- Maximum accepted importance-matrix tensor-name length. -/
def imatrixMaxNameBytes : Nat := 1024

/-- Parse an importance-matrix file, failing closed on truncation, malformed names, or any trailing
    byte (so a layout mismatch surfaces immediately instead of being silently tolerated). -/
def parseImatrix (buf : ByteArray) : Except String (Array ImatrixEntry) := Id.run do
  if buf.size < 4 then
    return .error s!"imatrix: file of {buf.size} B is shorter than the 4-byte entry count"
  let n := (readU32LE buf 0).toNat
  let mut off : Nat := 4
  let mut out : Array ImatrixEntry := #[]
  for _ in [0:n] do
    if off + 4 > buf.size then
      return .error s!"imatrix: truncated name length at offset {off} (file is {buf.size} B)"
    let nameLen := (readU32LE buf off).toNat
    off := off + 4
    if nameLen == 0 || nameLen > imatrixMaxNameBytes then
      return .error s!"imatrix: implausible name length {nameLen} at offset {off - 4}"
    if off + nameLen > buf.size then
      return .error s!"imatrix: truncated {nameLen}-byte name at offset {off}"
    match String.fromUTF8? (buf.extract off (off + nameLen)) with
    | none => return .error s!"imatrix: name at offset {off} is not valid UTF-8"
    | some name =>
      off := off + nameLen
      if off + 8 > buf.size then
        return .error s!"imatrix: truncated ncall/nval header for `{name}` at offset {off}"
      let ncall := (readU32LE buf off).toNat
      let nval := (readU32LE buf (off + 4)).toNat
      off := off + 8
      if off + nval * 4 > buf.size then
        return .error s!"imatrix: truncated {nval} values for `{name}` at offset {off}"
      let vals : Array Float :=
        Array.ofFn (n := nval) fun i => f32BitsToFloat (readU32LE buf (off + i.val * 4))
      off := off + nval * 4
      out := out.push { name := name, ncall := ncall, values := vals }
  if off != buf.size then
    return .error s!"imatrix: {buf.size - off} trailing byte(s) after {n} entr(ies)"
  return .ok out

end LeanInfer.Packer
