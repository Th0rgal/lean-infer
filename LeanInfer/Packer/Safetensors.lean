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
* `parseImatrix` — importance-matrix reader covering **both** `llama.cpp` layouts (legacy `.dat`
  including its trailer, and the current GGUF `--output-format gguf` default).

## Importance-matrix layouts (validated against `llama.cpp` `tools/imatrix/imatrix.cpp`)

`llama.cpp` writes two importance-matrix layouts, and both are implemented here:

* **legacy `.dat`** — `u32 nEntries; nEntries × { u32 nameLen; nameLen B UTF-8 name; u32 ncall;
  u32 nval; nval × f32 LE }`, then an optional **trailer** (`u32 nCalls; u32 datasetLen; datasetLen B
  UTF-8 dataset path`, also accepted without the `nCalls` field, or absent entirely). Stored values
  are already scaled as `(sum2 / count) × ncall`, so the per-column mean squared activation recovered
  here is `stored / ncall`. Exact consumption is enforced in every accepted variant, so a partial
  trailer or stray trailing bytes are rejected.
* **GGUF** (current default) — a real GGUF container carrying `general.type = "imatrix"` (string),
  `imatrix.datasets` (array of strings), `imatrix.chunk_count` (u32) and `imatrix.chunk_size` (u32),
  with F32 tensors per weight: `<name>.in_sum2` and `<name>.counts`. The importance vector of matrix
  `m` is `in_sum2[m, ·] / counts[m]`.

  Two writer generations are accepted, because both are in the wild and the pinned
  `tools/imatrix/imatrix.cpp` checkout is **not** what produced the real artifacts:
  * pinned checkout — 2-D shapes `[cols, nmat]` / `[1, nmat]` (`ggml_new_tensor_2d`);
  * current `llama.cpp` — flat 1-D shapes `[cols * nmat]` / `[nmat]`, plus a fifth metadata entry
    `imatrix.stats_schema` (array of 12 strings) and two extra per-weight tensors `<name>.in_sum` and
    `<name>.stats`, which this reader ignores. Both shapes were read directly from
    `qwen3asr.imatrix.audio+text-bilingual.gguf` on `dgx-spark` (GGUF v3, 784 tensors, 5 KVs,
    `chunk_count = 38`, `chunk_size = 4096`, first weight `blk.0.attn_k.weight` with
    `in_sum2` dims `[2048]`, `counts` dims `[1]`, `in_sum` dims `[2048]`, `stats` dims `[12]`).

  Both generations store the same row-major payload, so block `m` is values `[m * cols, (m + 1) * cols)`
  in either case; every other dimension combination is rejected.

`nmat > 1` occurs for merged 3-D (MoE) tensors, where one GGUF entry carries one block per expert;
entries therefore expose `blocks : Array (Array Float)` and `PackPlanEntry.expert` selects a block.
A block whose call count is zero (never activated) is reported as uniform weights, which is exactly
what the CLI already does for a missing entry; every structural problem still fails closed with the
observed offset. Real GGUF imatrix artifacts exist on `dgx-spark`
(`/home/th0rgal/scribe-models/imatrix/*.gguf`, Qwen3-ASR and Voxtral); no Qwen4 imatrix is reachable,
so the Qwen4 path is still exercised only by synthetic files.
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

/-! ## Importance-matrix (`imatrix`) readers -/

/-- One importance-matrix entry: per-column mean squared activation statistics for a named tensor.
    `blocks` holds one vector per matrix: a single block for dense tensors, one per expert for
    merged 3-D MoE tensors (`nmat > 1` in the GGUF layout). -/
structure ImatrixEntry where
  name   : String
  ncall  : Nat
  blocks : Array (Array Float)
  deriving Repr, Inhabited

/-- Maximum accepted importance-matrix tensor-name length. -/
def imatrixMaxNameBytes : Nat := 1024

/-! ### GGUF container (minimal, importance-matrix scoped) -/

/-- `"GGUF"` read as a little-endian `u32`. -/
def ggufMagic : UInt32 := 0x46554747

/-- `GGML_TYPE_F32`. -/
def ggufF32Type : Nat := 0

/-- Default GGUF data-section alignment (`general.alignment` overrides it). -/
def ggufDefaultAlignment : Nat := 32

def ggufMaxTensors : Nat := 1048576
def ggufMaxKvs : Nat := 65536
def ggufMaxDims : Nat := 8
def ggufMaxArrayElems : Nat := 16777216
def ggufMaxStringBytes : Nat := 1048576
def ggufMaxValueDepth : Nat := 64

/-- One GGUF metadata entry: key, value-type tag, and the offset of the value payload. -/
structure GgufKv where
  key : String
  ty  : Nat
  off : Nat
  deriving Repr, Inhabited

/-- One GGUF tensor-info record (`offset` is relative to the data section). -/
structure GgufTensorInfo where
  name   : String
  dims   : Array Nat
  ty     : Nat
  offset : Nat
  deriving Repr, Inhabited

/-- A parsed GGUF header: metadata, tensor infos, and the absolute offset of the data section. -/
structure GgufHeader where
  version   : Nat
  kvs       : Array GgufKv
  tensors   : Array GgufTensorInfo
  dataStart : Nat
  deriving Repr, Inhabited

/-- `true` when `buf` starts with the GGUF magic. -/
def looksLikeGguf (buf : ByteArray) : Bool :=
  buf.size ≥ 4 && readU32LE buf 0 == ggufMagic

/-- `s` ends with `suffix` (dependency-free, so it does not rely on a `String.endsWith` API). -/
def endsWithStr (s suffix : String) : Bool :=
  s.length ≥ suffix.length &&
    String.ofList (s.toList.drop (s.length - suffix.length)) == suffix

/-- Drop `suffix` from `s` when present. -/
def stripSuffix? (s suffix : String) : Option String :=
  if endsWithStr s suffix then
    some (String.ofList (s.toList.take (s.length - suffix.length)))
  else
    none

private def ggufNeed (buf : ByteArray) (off n : Nat) (what : String) : Except String Unit :=
  if off + n > buf.size then
    .error s!"gguf: truncated {what} at offset {off} (need {n} B, file is {buf.size} B)"
  else
    .ok ()

/-- Read a GGUF string (`u64` length + UTF-8 body) at `off`, returning it with the next offset. -/
private def ggufStringAt? (buf : ByteArray) (off : Nat) : Except String (String × Nat) :=
  ggufNeed buf off 8 "string length" >>= fun _ =>
  let len := (readU64LE buf off).toNat
  if len > ggufMaxStringBytes then
    .error s!"gguf: implausible string length {len} at offset {off}"
  else
    ggufNeed buf (off + 8) len "string body" >>= fun _ =>
    match String.fromUTF8? (buf.extract (off + 8) (off + 8 + len)) with
    | some s => .ok (s, off + 8 + len)
    | none => .error s!"gguf: string at offset {off} is not valid UTF-8"

/-- Read a `u32` at `off`. -/
private def ggufU32At? (buf : ByteArray) (off : Nat) (what : String) : Except String Nat :=
  ggufNeed buf off 4 what >>= fun _ => .ok (readU32LE buf off).toNat

/-- Byte width of a fixed-size GGUF scalar value type; `none` for variable-size types. -/
private def ggufScalarBytes? (ty : Nat) : Option Nat :=
  if ty == 0 || ty == 1 || ty == 7 then some 1
  else if ty == 2 || ty == 3 then some 2
  else if ty == 4 || ty == 5 || ty == 6 then some 4
  else if ty == 10 || ty == 11 || ty == 12 then some 8
  else none

/-- Skip one GGUF value of type `ty` at `off`, returning the offset just past it. The `Nat` argument
    is fuel bounding the array nesting depth (GGUF metadata nests at most a couple of levels). -/
private def ggufSkipValue (buf : ByteArray) (off : Nat) (ty : Nat) : Nat → Except String Nat
  | 0 =>
    .error s!"gguf: value nesting at offset {off} exceeds the {ggufMaxValueDepth}-level cap"
  | fuel + 1 =>
    if ty == 8 then
      ggufStringAt? buf off >>= fun (_, next) => .ok next
    else if ty == 9 then
      ggufNeed buf off 12 "array header" >>= fun _ =>
      let elemTy := (readU32LE buf off).toNat
      let count := (readU64LE buf (off + 4)).toNat
      if count > ggufMaxArrayElems then
        .error s!"gguf: array of {count} elements at offset {off} exceeds the {ggufMaxArrayElems} cap"
      else
        List.foldlM (fun cur _ => ggufSkipValue buf cur elemTy fuel) (off + 12) (List.range count)
    else
      match ggufScalarBytes? ty with
      | some w => ggufNeed buf off w "scalar value" >>= fun _ => .ok (off + w)
      | none => .error s!"gguf: unknown value type {ty} at offset {off}"

/-- Parse a GGUF v2/v3 header and locate the data section. Fails closed on unknown versions, unknown
    value types, implausible counts, malformed strings, and a data section beyond the file. -/
def parseGgufHeader? (buf : ByteArray) : Except String GgufHeader :=
  if buf.size < 24 then
    .error s!"gguf: file of {buf.size} B is shorter than the 24-byte header"
  else if readU32LE buf 0 != ggufMagic then
    .error "gguf: bad magic (expected \"GGUF\")"
  else
    let version := (readU32LE buf 4).toNat
    let tensorCount := (readU64LE buf 8).toNat
    let kvCount := (readU64LE buf 16).toNat
    if version != 2 && version != 3 then
      .error s!"gguf: unsupported version {version} (expected 2 or 3)"
    else if tensorCount > ggufMaxTensors then
      .error s!"gguf: tensor count {tensorCount} exceeds the {ggufMaxTensors} cap"
    else if kvCount > ggufMaxKvs then
      .error s!"gguf: kv count {kvCount} exceeds the {ggufMaxKvs} cap"
    else
      List.foldlM (fun (acc : Array GgufKv × Nat) _ =>
          ggufStringAt? buf acc.2 >>= fun (key, next) =>
          ggufU32At? buf next "kv value type" >>= fun ty =>
          ggufSkipValue buf (next + 4) ty ggufMaxValueDepth >>= fun after =>
          .ok (acc.1.push { key := key, ty := ty, off := next + 4 }, after))
        (#[], 24) (List.range kvCount) >>= fun (kvArr, offAfterKvs) =>
      List.foldlM (fun (acc : Array GgufTensorInfo × Nat) _ =>
          ggufStringAt? buf acc.2 >>= fun (name, next) =>
          ggufU32At? buf next s!"tensor `{name}` n_dims" >>= fun nd =>
          if nd == 0 || nd > ggufMaxDims then
            .error s!"gguf: tensor `{name}` has {nd} dims (1..{ggufMaxDims} expected)"
          else
            let dimsOff := next + 4
            ggufNeed buf dimsOff (nd * 8) s!"tensor `{name}` dims" >>= fun _ =>
            let tyOff := dimsOff + nd * 8
            ggufNeed buf tyOff 12 s!"tensor `{name}` type/offset" >>= fun _ =>
            .ok (acc.1.push
              { name := name
                dims := Array.ofFn (n := nd) fun i => (readU64LE buf (dimsOff + i.val * 8)).toNat
                ty := (readU32LE buf tyOff).toNat
                offset := (readU64LE buf (tyOff + 4)).toNat }, tyOff + 12))
        (#[], offAfterKvs) (List.range tensorCount) >>= fun (tensors, offAfterTensors) =>
      (match kvArr.find? (fun k => k.key == "general.alignment") with
        | some k =>
          if k.ty != 4 then .error "gguf: `general.alignment` is not a u32"
          else .ok (readU32LE buf k.off).toNat
        | none => .ok ggufDefaultAlignment) >>= fun align =>
      if align == 0 || align > 4096 || (align &&& (align - 1)) != 0 then
        .error s!"gguf: invalid data alignment {align}"
      else
        let dataStart := (offAfterTensors + align - 1) / align * align
        if dataStart > buf.size then
          .error s!"gguf: data section at {dataStart} B is beyond the {buf.size}-byte file"
        else
          .ok { version := version, kvs := kvArr, tensors := tensors, dataStart := dataStart }

/-- Resolve `(cols, nmat)` for one `<name>.in_sum2` / `<name>.counts` tensor pair.

    Two `llama.cpp` writer generations are accepted, because both are in the wild:

    * the pinned checkout (`tools/imatrix/imatrix.cpp`) writes `ggml_new_tensor_2d` shapes
      `[cols, nmat]` and `[1, nmat]`;
    * current `llama.cpp` — the producer of the real artifacts on `dgx-spark`
      (`qwen3asr.imatrix.*.gguf`, `voxtral.imatrix.*.gguf`) — writes **flat 1-D** shapes
      `[cols * nmat]` and `[nmat]`.

    Both store the same row-major payload, so block `m` is always values `[m * cols, (m + 1) * cols)`.
    Every other dimension combination is rejected. -/
private def imatrixDims? (base : String) (sumDims cntDims : Array Nat) :
    Except String (Nat × Nat) :=
  (match cntDims with
    | #[n] => .ok n
    | #[1, n] => .ok n
    | _ => .error s!"gguf imatrix: `{base}.counts` has dims {cntDims}, expected [nmat] or [1, nmat]")
  >>= fun nmat =>
  if nmat == 0 then
    .error s!"gguf imatrix: `{base}.counts` has nmat = 0"
  else
    match sumDims with
    | #[nval] =>
      if nval == 0 then
        .error s!"gguf imatrix: `{base}.in_sum2` has nval = 0"
      else if nval % nmat != 0 then
        .error s!"gguf imatrix: `{base}.in_sum2` has {nval} values, not a multiple of nmat = {nmat}"
      else .ok (nval / nmat, nmat)
    | #[cols, m] =>
      if cols == 0 then
        .error s!"gguf imatrix: `{base}.in_sum2` has cols = 0"
      else if m != nmat then
        .error s!"gguf imatrix: `{base}.in_sum2` has nmat = {m} but `{base}.counts` has {nmat}"
      else .ok (cols, nmat)
    | _ => .error s!"gguf imatrix: `{base}.in_sum2` has dims {sumDims}, expected [nval] or [cols, nmat]"

/-- Parse a GGUF importance-matrix file (`--output-format gguf`, the `llama.cpp` default).
    Returns one entry per `<name>.in_sum2` tensor, with the importance vectors normalized by the
    matching `<name>.counts` block and split into one block per matrix (`nmat`). -/
def parseImatrixGguf (buf : ByteArray) : Except String (Array ImatrixEntry) :=
  parseGgufHeader? buf >>= fun hdr =>
  (match hdr.kvs.find? (fun k => k.key == "general.type") with
    | some k =>
      if k.ty != 8 then .error "gguf imatrix: `general.type` is not a string"
      else
        ggufStringAt? buf k.off >>= fun (v, _) =>
        if v != "imatrix" then .error s!"gguf: `general.type` is `{v}`, expected `imatrix`"
        else .ok ()
    | none => .error "gguf imatrix: missing `general.type`") >>= fun _ =>
  (match hdr.kvs.find? (fun k => k.key == "imatrix.chunk_count") with
    | some k =>
      if k.ty != 4 then .error "gguf imatrix: `imatrix.chunk_count` is not a u32"
      else .ok (readU32LE buf k.off).toNat
    | none => .error "gguf imatrix: missing `imatrix.chunk_count`") >>= fun chunkCount =>
  (match hdr.kvs.find? (fun k => k.key == "imatrix.chunk_size") with
    | some k =>
      if k.ty != 4 then .error "gguf imatrix: `imatrix.chunk_size` is not a u32"
      else .ok ()
    | none => .ok ()) >>= fun _ =>
  let bases : Array String := Id.run do
    let mut acc : Array String := #[]
    for t in hdr.tensors do
      match stripSuffix? t.name ".in_sum2" with
      | some b => acc := acc.push b
      | none => pure ()
    return acc
  if bases.isEmpty then
    .error "gguf imatrix: no `<name>.in_sum2` tensors"
  else
    bases.foldlM (init := (#[] : Array ImatrixEntry)) fun (acc : Array ImatrixEntry) base =>
      let sumName := base ++ ".in_sum2"
      let cntName := base ++ ".counts"
      (match hdr.tensors.find? (fun t => t.name == sumName) with
        | some t => .ok t
        | none => .error s!"gguf imatrix: tensor `{sumName}` disappeared during parsing") >>= fun sumT =>
      (match hdr.tensors.find? (fun t => t.name == cntName) with
        | some t => .ok t
        | none => .error s!"gguf imatrix: `{sumName}` has no matching `{cntName}`") >>= fun cntT =>
      if sumT.ty != ggufF32Type then
        .error s!"gguf imatrix: `{sumName}` has ggml type {sumT.ty}, expected F32 (0)"
      else if cntT.ty != ggufF32Type then
        .error s!"gguf imatrix: `{cntName}` has ggml type {cntT.ty}, expected F32 (0)"
      else
        imatrixDims? base sumT.dims cntT.dims >>= fun (cols, nmat) =>
          let sumAt := hdr.dataStart + sumT.offset
          let cntAt := hdr.dataStart + cntT.offset
          if sumAt + cols * nmat * 4 > buf.size then
            .error s!"gguf imatrix: `{sumName}` payload ends at {sumAt + cols * nmat * 4} B, beyond the {buf.size}-byte file"
          else if cntAt + nmat * 4 > buf.size then
            .error s!"gguf imatrix: `{cntName}` payload ends at {cntAt + nmat * 4} B, beyond the {buf.size}-byte file"
          else
            ((List.range nmat).foldlM (init := (#[] : Array (Array Float)))
              fun (blocks : Array (Array Float)) m =>
                let cnt := f32BitsToFloat (readU32LE buf (cntAt + m * 4))
                if !(cnt > 0.0) then
                  -- a matrix that was never activated carries no importance information; uniform
                  -- weights match the CLI's missing-entry fallback instead of injecting infinities
                  .ok (blocks.push (Array.replicate cols 1.0))
                else
                  .ok (blocks.push (Array.ofFn (n := cols) fun i =>
                    f32BitsToFloat (readU32LE buf (sumAt + (m * cols + i.val) * 4)) / cnt)))
              >>= fun (blocks : Array (Array Float)) =>
            .ok (acc.push { name := base, ncall := chunkCount, blocks := blocks })

/-! ### Legacy `.dat` importance matrix -/

/-- Parse a legacy `llama.cpp` importance-matrix file, including the optional trailing
    `n_calls` + dataset-path record (accepted with or without the `n_calls` field, or absent), and
    normalize the stored `(sum2 / count) × ncall` values back to per-column mean squared activations
    (`stored / ncall`). Exact consumption is enforced in every accepted variant. -/
def parseImatrixLegacy (buf : ByteArray) : Except String (Array ImatrixEntry) := Id.run do
  if buf.size < 4 then
    return .error s!"imatrix: file of {buf.size} B is shorter than the 4-byte entry count"
  let n := (readU32LE buf 0).toNat
  if n == 0 then
    return .error "imatrix: entry count is 0"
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
      if nval > 0x7FFFFFFF then
        return .error s!"imatrix: `{name}` has a negative nval (llama.cpp skipped-tensor marker), which this packer does not accept"
      if nval == 0 then
        return .error s!"imatrix: `{name}` has nval = 0"
      if off + nval * 4 > buf.size then
        return .error s!"imatrix: truncated {nval} values for `{name}` at offset {off}"
      let vals : Array Float :=
        Array.ofFn (n := nval) fun i => f32BitsToFloat (readU32LE buf (off + i.val * 4))
      off := off + nval * 4
      -- stored values are `(sum2 / count) × ncall`; `ncall = 0` means the tensor was never
      -- activated, so uniform weights carry the same "no information" meaning as a missing entry
      let meanSq :=
        if ncall == 0 then Array.replicate nval 1.0
        else vals.map (fun v => v / Float.ofNat ncall)
      let entry : ImatrixEntry := { name := name, ncall := ncall, blocks := #[meanSq] }
      out := out.push entry
  -- Trailer variants written by different `llama.cpp` revisions: nothing at all, or a
  -- `u32 datasetLen; path` record, or `u32 n_calls; u32 datasetLen; path`. Every accepted variant
  -- must consume the file exactly, so a partial trailer or stray bytes are still rejected.
  let datasetPathAt? (start : Nat) : Option String :=
    if start + 4 > buf.size then none
    else
      let len := (readU32LE buf start).toNat
      if len > imatrixMaxNameBytes then none
      else if start + 4 + len != buf.size then none
      else String.fromUTF8? (buf.extract (start + 4) (start + 4 + len))
  if off == buf.size then
    return .ok out
  else if (datasetPathAt? (off + 4)).isSome then
    return .ok out
  else if (datasetPathAt? off).isSome then
    return .ok out
  else
    return .error s!"imatrix: {buf.size - off} byte(s) after {n} entr(ies) do not form a legacy trailer"

/-- Parse an importance-matrix file in either `llama.cpp` layout: GGUF when the file starts with the
    GGUF magic, legacy `.dat` otherwise. -/
def parseImatrix (buf : ByteArray) : Except String (Array ImatrixEntry) :=
  if looksLikeGguf buf then parseImatrixGguf buf else parseImatrixLegacy buf

end LeanInfer.Packer
