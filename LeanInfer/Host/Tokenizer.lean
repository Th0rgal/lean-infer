/-!
# Qwen4 `tiktoken.model` BPE & Chat Protocol Encoder

100% pure Lean 4 (`Init`-only) implementation of the Qwen4 byte-level BPE tokenizer (`tiktoken.model`,
248,044 base tokens + 276 special/reserved tokens = 248,320 total vocabulary) and segment-isolated
`Qwen4ChatEncoder` (`allowSpecial = true` only on protocol scaffolding; user/data segments never
match special tokens, preventing control-token injection).
-/

namespace LeanInfer.Host

/-- FNV-1a-64 hash of a `ByteArray`. -/
def fnv1aBytes (b : ByteArray) : UInt64 := Id.run do
  let mut h : UInt64 := 0xcbf29ce484222325
  for i in [:b.size] do
    h := (h ^^^ (b.get! i).toUInt64) * 0x100000001b3
  return h

/-- Compact open-addressed power-of-two `ByteArray → UInt32` rank table (`Init`-only). -/
structure BpeRankMap where
  mask  : Nat
  count : Nat
  keys  : Array ByteArray
  vals  : Array UInt32
  used  : Array Bool
  deriving Inhabited

namespace BpeRankMap

def emptyWithCapacity (n : Nat) : BpeRankMap := Id.run do
  let mut cap := 16
  while cap < n * 2 + 8 do
    cap := cap * 2
  return {
    mask  := cap - 1
    count := 0
    keys  := Array.replicate cap ByteArray.empty
    vals  := Array.replicate cap 0
    used  := Array.replicate cap false }

private def insertRaw (m : BpeRankMap) (k : ByteArray) (v : UInt32) : BpeRankMap := Id.run do
  let ⟨mask, count, keys0, vals0, used0⟩ := m
  if used0.isEmpty then return ⟨mask, count, keys0, vals0, used0⟩
  let mut idx := (fnv1aBytes k).toNat &&& mask
  let mut keys := keys0
  let mut vals := vals0
  let mut used := used0
  let cap := used.size
  for _ in [:cap] do
    if !used[idx]! then
      keys := keys.set! idx k
      vals := vals.set! idx v
      used := used.set! idx true
      return ⟨mask, count + 1, keys, vals, used⟩
    else if keys[idx]! == k then
      vals := vals.set! idx v
      return ⟨mask, count, keys, vals, used⟩
    idx := (idx + 1) &&& mask
  return ⟨mask, count, keys, vals, used⟩

/-- Insert `(k, v)`, doubling capacity whenever load factor would exceed `0.5`. -/
def insert (m : BpeRankMap) (k : ByteArray) (v : UInt32) : BpeRankMap := Id.run do
  let mut m1 := m
  if m1.used.isEmpty then
    m1 := emptyWithCapacity 8
  else if (m1.count + 1) * 2 > m1.used.size then
    let oldKeys := m1.keys
    let oldVals := m1.vals
    let oldUsed := m1.used
    let mut grown := emptyWithCapacity m1.used.size
    for i in [:oldUsed.size] do
      if oldUsed[i]! then
        grown := insertRaw grown oldKeys[i]! oldVals[i]!
    m1 := grown
  return insertRaw m1 k v

def get? (m : BpeRankMap) (k : ByteArray) : Option UInt32 := Id.run do
  if m.used.isEmpty then return none
  let mut idx := (fnv1aBytes k).toNat &&& m.mask
  for _ in [:m.used.size] do
    if !m.used[idx]! then return none
    if m.keys[idx]! == k then return some m.vals[idx]!
    idx := (idx + 1) &&& m.mask
  return none

end BpeRankMap

/-- Maximum accepted BPE / special token ID (`1,000,000`; Qwen4 uses `0..248319`), preventing OOM on malformed files. -/
def maxTiktokenRank : Nat := 1000000

/-- Maximum single pre-tokenizer piece character run (`512`) so pathological whitespace-free inputs cannot trigger $O(L^3)$ BPE merges. -/
def maxBpePieceChars : Nat := 512

/-- Canonical Qwen4 control-token IDs (`248044..248076`). -/
def qwen4EndOfTextId : UInt32 := 248044
def qwen4ImStartId   : UInt32 := 248045
def qwen4ImEndId     : UInt32 := 248046
def qwen4ToolCallOId : UInt32 := 248058
def qwen4ToolCallCId : UInt32 := 248059
def qwen4ThinkOId    : UInt32 := 248068
def qwen4ThinkCId    : UInt32 := 248069

/-- Built-in Qwen4 special tokens (`tokenizer_config.json` `added_tokens_decoder`). -/
def qwen4SpecialTokens : List (String × UInt32) :=
  [ ("<|endoftext|>", 248044), ("<|im_start|>", 248045), ("<|im_end|>", 248046)
  , ("<|object_ref_start|>", 248047), ("<|object_ref_end|>", 248048)
  , ("<|box_start|>", 248049), ("<|box_end|>", 248050)
  , ("<|quad_start|>", 248051), ("<|quad_end|>", 248052)
  , ("<|vision_start|>", 248053), ("<|vision_end|>", 248054)
  , ("<|vision_pad|>", 248055), ("<|image_pad|>", 248056), ("<|video_pad|>", 248057)
  , ("<tool_call>", 248058), ("</tool_call>", 248059)
  , ("<|fim_prefix|>", 248060), ("<|fim_middle|>", 248061)
  , ("<|fim_suffix|>", 248062), ("<|fim_pad|>", 248063)
  , ("<|repo_name|>", 248064), ("<|file_sep|>", 248065)
  , ("<tool_response>", 248066), ("</tool_response>", 248067)
  , ("<think>", 248068), ("</think>", 248069)
  , ("<|audio_start|>", 248070), ("<|audio_end|>", 248071)
  , ("<tts_pad>", 248072), ("<tts_text_bos>", 248073)
  , ("<tts_text_eod>", 248074), ("<tts_text_bos_single>", 248075)
  , ("<|audio_pad|>", 248076) ]

/-- Loaded BPE merge table, reverse byte vocabulary, and special-token table. -/
structure Qwen4Tokenizer where
  ranks : BpeRankMap
  idToBytes : Array ByteArray
  firstSpecial : UInt32
  specials : List (String × UInt32)

instance : Inhabited Qwen4Tokenizer where
  default := { ranks := default, idToBytes := #[], firstSpecial := 0, specials := [] }

/-- True when `id` is `<|im_end|>` or `<|endoftext|>` (either canonical Qwen4 IDs or configured in `tok.specials`). -/
def isQwen4StopToken (tok : Qwen4Tokenizer) (id : UInt32) : Bool :=
  id == qwen4ImEndId || id == qwen4EndOfTextId ||
  tok.specials.any fun (s, sid) => sid == id && (s == "<|im_end|>" || s == "<|endoftext|>")

private def b64Val (b : UInt8) : Option UInt32 :=
  if 65 ≤ b && b ≤ 90 then some (b.toUInt32 - 65)
  else if 97 ≤ b && b ≤ 122 then some (b.toUInt32 - 71)
  else if 48 ≤ b && b ≤ 57 then some (b.toUInt32 + 4)
  else if b == 43 then some 62
  else if b == 47 then some 63
  else none

/-- Decode standard padded Base64 bytes `[start, stop)` from `raw`. -/
def decodeBase64Slice? (raw : ByteArray) (start stop : Nat) : Option ByteArray := Id.run do
  if start ≥ stop || stop > raw.size then return none
  let len := stop - start
  if len == 0 || len % 4 != 0 then return none
  let mut out := ByteArray.emptyWithCapacity ((len / 4) * 3)
  let mut i := start
  while i + 4 ≤ stop do
    let c0 := raw.get! i
    let c1 := raw.get! (i + 1)
    let c2 := raw.get! (i + 2)
    let c3 := raw.get! (i + 3)
    let some v0 := b64Val c0 | return none
    let some v1 := b64Val c1 | return none
    if c2 == 61 then
      if c3 != 61 || i + 4 != stop then return none
      let w := (v0 <<< 18) ||| (v1 <<< 12)
      out := out.push ((w >>> 16).toUInt8)
    else if c3 == 61 then
      if i + 4 != stop then return none
      let some v2 := b64Val c2 | return none
      let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6)
      out := out.push ((w >>> 16).toUInt8)
      out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
    else
      let some v2 := b64Val c2 | return none
      let some v3 := b64Val c3 | return none
      let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6) ||| v3
      out := out.push ((w >>> 16).toUInt8)
      out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
      out := out.push ((w &&& 0xFF).toUInt8)
    i := i + 4
  return some out

private def parseDecimalSlice? (raw : ByteArray) (start stop : Nat) : Option UInt32 := Id.run do
  if start ≥ stop || stop > raw.size then return none
  let mut acc : Nat := 0
  for i in [start:stop] do
    let b := raw.get! i
    if b < 48 || b > 57 then return none
    acc := acc * 10 + (b.toNat - 48)
    if acc > maxTiktokenRank then return none
  return some acc.toUInt32

/-- Parse `tiktoken.model` raw bytes (`<base64> <rank>` per line) + attach `specials`. -/
def parseTiktokenBytes (raw : ByteArray)
    (specials : List (String × UInt32) := qwen4SpecialTokens) : Except String Qwen4Tokenizer := Id.run do
  let mut entries : Array (ByteArray × UInt32) := Array.mkEmpty 256
  let mut maxId : Nat := 0
  let mut pos : Nat := 0
  let n := raw.size
  while pos < n do
    let mut lineEnd := pos
    while lineEnd < n && raw.get! lineEnd != 10 do
      lineEnd := lineEnd + 1
    let mut stop := lineEnd
    if stop > pos && raw.get! (stop - 1) == 13 then
      stop := stop - 1
    if stop > pos then
      let mut sp := pos
      while sp < stop && raw.get! sp != 32 do
        sp := sp + 1
      if sp ≥ stop then
        return .error s!"tiktoken.model: missing space separator near byte {pos}"
      let some tokBytes := decodeBase64Slice? raw pos sp
        | return .error s!"tiktoken.model: invalid base64 near byte {pos}"
      let mut rankStart := sp + 1
      while rankStart < stop && raw.get! rankStart == 32 do
        rankStart := rankStart + 1
      let some rank := parseDecimalSlice? raw rankStart stop
        | return .error s!"tiktoken.model: invalid or out-of-range rank near byte {pos}"
      if entries.size ≥ maxTiktokenRank then
        return .error "tiktoken.model: entry count exceeds maxTiktokenRank"
      entries := entries.push (tokBytes, rank)
      if rank.toNat > maxId then maxId := rank.toNat
    pos := lineEnd + 1
  if entries.isEmpty then
    return .error "tiktoken.model: empty vocabulary"
  let baseCount := entries.size
  if maxId > baseCount + 1024 then
    return .error s!"tiktoken.model: sparse rank {maxId} exceeds baseCount ({baseCount}) + 1024"
  for (_, sid) in specials do
    if sid.toNat > maxTiktokenRank then
      return .error s!"tiktoken.model: special token ID {sid} exceeds maxTiktokenRank"
    if sid.toNat > maxId then maxId := sid.toNat
  let vocabSize := max maxId (baseCount + 275) + 1
  if vocabSize > maxTiktokenRank + 277 then
    return .error s!"tiktoken.model: vocabSize {vocabSize} exceeds cap"
  let mut idToBytes := Array.replicate vocabSize ByteArray.empty
  let mut ranks := BpeRankMap.emptyWithCapacity entries.size
  for (tb, rk) in entries do
    ranks := ranks.insert tb rk
    if rk.toNat < idToBytes.size then
      idToBytes := idToBytes.set! rk.toNat tb
  for i in [baseCount : vocabSize] do
    let placeholder := s!"<|reserved_token_{i}|>".toUTF8
    idToBytes := idToBytes.set! i placeholder
  for (s, sid) in specials do
    if sid.toNat < idToBytes.size then
      idToBytes := idToBytes.set! sid.toNat s.toUTF8
  return .ok { ranks, idToBytes, firstSpecial := baseCount.toUInt32, specials }

/-- Load `tiktoken.model` from a file path (or `<dir>/tiktoken.model` if given a directory). -/
def loadQwen4Tokenizer (path : System.FilePath) : IO Qwen4Tokenizer := do
  let file ← if ← path.isDir then pure (path / "tiktoken.model") else pure path
  let raw ← IO.FS.readBinFile file
  match parseTiktokenBytes raw qwen4SpecialTokens with
  | .ok tok => return tok
  | .error msg => throw (IO.userError msg)

private def isCrLf (c : Char) : Bool := c == '\r' || c == '\n'

private def isWs (c : Char) : Bool :=
  c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\x0b' || c == '\x0c' ||
  c.toNat == 0x00A0 || c.toNat == 0x2000 || c.toNat == 0x3000

private def isDigitChar (c : Char) : Bool :=
  ('0' ≤ c && c ≤ '9') || (0x0660 ≤ c.toNat && c.toNat ≤ 0x0669) ||
  (0xFF10 ≤ c.toNat && c.toNat ≤ 0xFF19)

private def isLetterOrMark (c : Char) : Bool :=
  ('A' ≤ c && c ≤ 'Z') || ('a' ≤ c && c ≤ 'z') ||
  let u := c.toNat
  (0x00C0 ≤ u && u ≤ 0x02AF && u != 0x00D7 && u != 0x00F7) ||
  (0x0300 ≤ u && u ≤ 0x1FFF) ||
  (0x3040 ≤ u && u ≤ 0x9FFF) ||
  (0xAC00 ≤ u && u ≤ 0xD7AF)

private def toLowerAscii (c : Char) : Char :=
  if 'A' ≤ c && c ≤ 'Z' then Char.ofNat (c.toNat + 32) else c

private def contractionLen (cs : Array Char) (i : Nat) : Nat :=
  if h0 : i < cs.size then
    if cs[i] != '\'' then 0
    else if i + 2 < cs.size then
      let c1 := toLowerAscii (cs.getD (i + 1) ' ')
      let c2 := toLowerAscii (cs.getD (i + 2) ' ')
      if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') then 3
      else if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' then 2
      else 0
    else if i + 1 < cs.size then
      let c1 := toLowerAscii (cs.getD (i + 1) ' ')
      if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' then 2 else 0
    else 0
  else 0

private def isPunctSym (c : Char) : Bool :=
  !isWs c && !isLetterOrMark c && !isDigitChar c

private def pushChunkedUtf8 (out : Array ByteArray) (cs : Array Char) (start stop : Nat) : Array ByteArray := Id.run do
  let mut res := out
  let mut p := start
  while p < stop do
    let q := min stop (p + maxBpePieceChars)
    let mut s := ""
    for k in [p:q] do
      s := s.push (cs.getD k ' ')
    res := res.push s.toUTF8
    p := q
  return res

/-- Qwen4 `pat_str` pre-tokenizer producing UTF-8 pieces (runs capped to `maxBpePieceChars`). -/
def preTokenize (text : String) : Array ByteArray := Id.run do
  let cs := text.toList.toArray
  let n := cs.size
  let mut out : Array ByteArray := #[]
  let mut i : Nat := 0
  while i < n do
    let c := cs.getD i ' '
    let cl := contractionLen cs i
    if cl > 0 then
      out := pushChunkedUtf8 out cs i (i + cl)
      i := i + cl
    else if isLetterOrMark c ||
        (!isCrLf c && !isDigitChar c && i + 1 < n && isLetterOrMark (cs.getD (i + 1) ' ')) then
      let mut j := if isLetterOrMark c then i + 1 else i + 2
      while j < n && isLetterOrMark (cs.getD j ' ') do
        j := j + 1
      out := pushChunkedUtf8 out cs i j
      i := j
    else if isDigitChar c then
      out := pushChunkedUtf8 out cs i (i + 1)
      i := i + 1
    else if isPunctSym c || (c == ' ' && i + 1 < n && isPunctSym (cs.getD (i + 1) ' ')) then
      let mut j := if c == ' ' then i + 2 else i + 1
      while j < n && isPunctSym (cs.getD j ' ') do
        j := j + 1
      while j < n && isCrLf (cs.getD j ' ') do
        j := j + 1
      out := pushChunkedUtf8 out cs i j
      i := j
    else if isWs c then
      let mut wsEnd := i + 1
      let mut lastNl : Option Nat := if isCrLf c then some (i + 1) else none
      while wsEnd < n && isWs (cs.getD wsEnd ' ') do
        if isCrLf (cs.getD wsEnd ' ') then
          lastNl := some (wsEnd + 1)
        wsEnd := wsEnd + 1
      match lastNl with
      | some nlStop =>
        out := pushChunkedUtf8 out cs i nlStop
        i := nlStop
      | none =>
        if wsEnd == n then
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
        else if wsEnd - i > 1 then
          out := pushChunkedUtf8 out cs i (wsEnd - 1)
          i := wsEnd - 1
        else
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
    else
      out := pushChunkedUtf8 out cs i (i + 1)
      i := i + 1
  return out

/-- Standard tiktoken byte-pair merge on one pre-tokenized byte piece. -/
def bpeEncodePiece (tok : Qwen4Tokenizer) (piece : ByteArray) : Array UInt32 := Id.run do
  if piece.isEmpty then return #[]
  if let some id := tok.ranks.get? piece then
    return #[id]
  let mut parts : Array ByteArray := Array.mkEmpty piece.size
  for i in [:piece.size] do
    parts := parts.push (ByteArray.mk #[piece.get! i])
  let mut fuel := piece.size
  while fuel > 0 && parts.size > 1 do
    fuel := fuel - 1
    let mut bestIdx : Option Nat := none
    let mut bestRank : UInt32 := 0xFFFFFFFF
    for i in [:parts.size - 1] do
      let merged := (parts.getD i ByteArray.empty) ++ (parts.getD (i + 1) ByteArray.empty)
      if let some rk := tok.ranks.get? merged then
        if bestIdx.isNone || rk < bestRank then
          bestRank := rk
          bestIdx := some i
    match bestIdx with
    | none => fuel := 0
    | some idx =>
      let mut nextParts : Array ByteArray := Array.mkEmpty (parts.size - 1)
      for k in [:idx] do
        nextParts := nextParts.push (parts.getD k ByteArray.empty)
      nextParts := nextParts.push ((parts.getD idx ByteArray.empty) ++ (parts.getD (idx + 1) ByteArray.empty))
      for k in [idx + 2 : parts.size] do
        nextParts := nextParts.push (parts.getD k ByteArray.empty)
      parts := nextParts
  let mut ids : Array UInt32 := Array.mkEmpty parts.size
  for p in parts do
    if let some id := tok.ranks.get? p then
      ids := ids.push id
    else
      for i in [:p.size] do
        if let some bid := tok.ranks.get? (ByteArray.mk #[p.get! i]) then
          ids := ids.push bid
  return ids

private def encodeOrdinary (tok : Qwen4Tokenizer) (text : String) : Array UInt32 := Id.run do
  let mut out : Array UInt32 := #[]
  for piece in preTokenize text do
    out := out ++ bpeEncodePiece tok piece
  return out

private def findEarliestSpecial (specials : List (String × UInt32)) (s : String) :
    Option (String × String × UInt32) := Id.run do
  let mut best : Option (Nat × String × String × UInt32) := none
  for (pat, sid) in specials do
    if !pat.isEmpty then
      let parts := s.splitOn pat
      match parts with
      | pre :: rest :: tail =>
        let after := String.intercalate pat (rest :: tail)
        let preLen := pre.utf8ByteSize
        match best with
        | none => best := some (preLen, pre, after, sid)
        | some (curLen, _, _, _) =>
          if preLen < curLen then
            best := some (preLen, pre, after, sid)
      | _ => pure ()
  return best.map fun (_, pre, after, sid) => (pre, after, sid)

/-- Tokenize one segment. When `allowSpecial = false`, control-looking text stays ordinary bytes. -/
def encodeSegment (tok : Qwen4Tokenizer) (text : String) (allowSpecial : Bool := false) : Array UInt32 :=
  if text.isEmpty then #[]
  else if !allowSpecial then encodeOrdinary tok text
  else Id.run do
    let mut rem := text
    let mut out : Array UInt32 := #[]
    let mut fuel := text.utf8ByteSize + 1
    while fuel > 0 && !rem.isEmpty do
      fuel := fuel - 1
      match findEarliestSpecial tok.specials rem with
      | none =>
        out := out ++ encodeOrdinary tok rem
        rem := ""
      | some (pre, after, sid) =>
        if !pre.isEmpty then
          out := out ++ encodeOrdinary tok pre
        out := out.push sid
        rem := after
    return out

/-- One OpenAI-compatible chat message. -/
structure ChatMessage where
  role : String
  content : String
  reasoningContent : String := ""
  deriving Repr, Inhabited, BEq

/-- Qwen4 segment-isolated chat protocol encoder (`encoding_qwen4.py`). -/
def encodeChatMessages (tok : Qwen4Tokenizer) (messages : List ChatMessage)
    (addGenerationPrompt : Bool := true) (reasoningEffort : String := "high") : Array UInt32 := Id.run do
  let normRole (r : String) : String := if r == "developer" then "system" else r
  let mut msgs := messages.map fun m => { m with role := normRole m.role }
  if reasoningEffort == "xhigh" || reasoningEffort == "high" ||
     reasoningEffort == "low" || reasoningEffort == "off" then
    msgs := { role := "system", content := s!"Reasoning effort is set to {reasoningEffort}." } :: msgs
  let mut out : Array UInt32 := #[]
  for m in msgs do
    if m.role == "system" then
      out := out ++ encodeSegment tok "<|im_start|>system\n" true
      out := out ++ encodeSegment tok m.content false
      out := out ++ encodeSegment tok "<|im_end|>\n" true
    else if m.role == "user" then
      out := out ++ encodeSegment tok "<|im_start|>user\n" true
      out := out ++ encodeSegment tok m.content false
      out := out ++ encodeSegment tok "<|im_end|>\n" true
    else if m.role == "tool" then
      out := out ++ encodeSegment tok "<|im_start|>tool\n" true
      out := out ++ encodeSegment tok m.content false
      out := out ++ encodeSegment tok "\n<|im_end|>\n" true
    else if m.role == "assistant" then
      out := out ++ encodeSegment tok "<|im_start|>assistant\n" true
      out := out ++ encodeSegment tok "<think>" true
      let rTrim := m.reasoningContent.trimAscii.toString
      if !rTrim.isEmpty then
        out := out ++ encodeSegment tok rTrim false
      out := out ++ encodeSegment tok "</think>" true
      let cTrim := m.content.trimAscii.toString
      if !cTrim.isEmpty then
        out := out ++ encodeSegment tok cTrim false
      out := out ++ encodeSegment tok "<|im_end|>\n" true
  if addGenerationPrompt then
    out := out ++ encodeSegment tok "<|im_start|>assistant\n<think>" true
    if reasoningEffort == "off" then
      out := out ++ encodeSegment tok "</think>" true
  return out

/-- Truncate a generated token list at the first Qwen4 stop token (`<|im_end|>` or `<|endoftext|>`). -/
def truncateAtStopToken (tok : Qwen4Tokenizer) (ids : List Nat) : List Nat :=
  match ids with
  | [] => []
  | t :: rest =>
    if isQwen4StopToken tok t.toUInt32 then []
    else t :: truncateAtStopToken tok rest

/-- Decode token IDs back to UTF-8 text (`skipSpecial = true` omits `>= firstSpecial` and stops at `<|im_end|>`/`<|endoftext|>`). -/
def decodeIds (tok : Qwen4Tokenizer) (ids : Array UInt32) (skipSpecial : Bool := false) : String := Id.run do
  let mut raw := ByteArray.empty
  let mut stopped := false
  for id in ids do
    if !stopped then
      if skipSpecial && isQwen4StopToken tok id then
        stopped := true
      else if !(skipSpecial && id ≥ tok.firstSpecial) then
        if h : id.toNat < tok.idToBytes.size then
          raw := raw ++ tok.idToBytes[id.toNat]
  return String.fromUTF8Lossy raw

/-- Split `buf` into `(completeUtf8Prefix, incompleteTrailingBytes)` so SSE token streaming
    never corrupts multi-byte UTF-8 sequences split across adjacent BPE tokens. -/
def splitCompleteUtf8Prefix (buf : ByteArray) : ByteArray × ByteArray := Id.run do
  let n := buf.size
  if n == 0 then return (ByteArray.empty, ByteArray.empty)
  -- Inspect up to the last 3 bytes for an unfinished UTF-8 multi-byte starter
  let mut checkIdx := n
  let minIdx := if n > 3 then n - 3 else 0
  let mut i := n
  while i > minIdx do
    i := i - 1
    let b := buf.get! i
    if (b &&& 0xC0) != 0x80 then
      -- Found leading byte at index `i`
      let needed : Nat :=
        if (b &&& 0x80) == 0 then 1
        else if (b &&& 0xE0) == 0xC0 then 2
        else if (b &&& 0xF0) == 0xE0 then 3
        else if (b &&& 0xF8) == 0xF0 then 4
        else 1
      if i + needed > n then
        checkIdx := i
      i := minIdx
  if checkIdx == n then
    return (buf, ByteArray.empty)
  else
    return (buf.extract 0 checkIdx, buf.extract checkIdx n)

private def skipWsChars : List Char → List Char
  | ' ' :: cs | '\n' :: cs | '\r' :: cs | '\t' :: cs => skipWsChars cs
  | cs => cs

private def hexDigitVal? (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

private def parseHex4? : List Char → Option (Nat × List Char)
  | c0 :: c1 :: c2 :: c3 :: rest =>
    match hexDigitVal? c0, hexDigitVal? c1, hexDigitVal? c2, hexDigitVal? c3 with
    | some v0, some v1, some v2, some v3 =>
      some ((v0 * 4096) + (v1 * 256) + (v2 * 16) + v3, rest)
    | _, _, _, _ => none
  | _ => none

private def parseJsonStringBodyGo : Nat → List Char → List Char → Option (String × List Char)
  | 0, _, _ => none
  | _ + 1, [], _ => none
  | _ + 1, '\"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | fuel + 1, '\\' :: '\"' :: rest, acc => parseJsonStringBodyGo fuel rest ('\"' :: acc)
  | fuel + 1, '\\' :: '\\' :: rest, acc => parseJsonStringBodyGo fuel rest ('\\' :: acc)
  | fuel + 1, '\\' :: '/' :: rest, acc => parseJsonStringBodyGo fuel rest ('/' :: acc)
  | fuel + 1, '\\' :: 'b' :: rest, acc => parseJsonStringBodyGo fuel rest ('\x08' :: acc)
  | fuel + 1, '\\' :: 'f' :: rest, acc => parseJsonStringBodyGo fuel rest ('\x0c' :: acc)
  | fuel + 1, '\\' :: 'n' :: rest, acc => parseJsonStringBodyGo fuel rest ('\n' :: acc)
  | fuel + 1, '\\' :: 'r' :: rest, acc => parseJsonStringBodyGo fuel rest ('\r' :: acc)
  | fuel + 1, '\\' :: 't' :: rest, acc => parseJsonStringBodyGo fuel rest ('\t' :: acc)
  | fuel + 1, '\\' :: 'u' :: rest, acc =>
    match parseHex4? rest with
    | none => none
    | some (hi, rest1) =>
      if 0xD800 ≤ hi && hi ≤ 0xDBFF then
        match rest1 with
        | '\\' :: 'u' :: rest2 =>
          match parseHex4? rest2 with
          | some (lo, rest3) =>
            if 0xDC00 ≤ lo && lo ≤ 0xDFFF then
              let cp := 0x10000 + ((hi - 0xD800) * 1024) + (lo - 0xDC00)
              parseJsonStringBodyGo fuel rest3 (Char.ofNat cp :: acc)
            else
              parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
          | none => none
        | _ => parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
      else if 0xDC00 ≤ hi && hi ≤ 0xDFFF then
        parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
      else
        parseJsonStringBodyGo fuel rest1 (Char.ofNat hi :: acc)
  | _ + 1, '\\' :: _ :: _, _ => none
  | fuel + 1, c :: rest, acc => parseJsonStringBodyGo fuel rest (c :: acc)

private def parseJsonStringBody (cs : List Char) (acc : List Char) : Option (String × List Char) :=
  parseJsonStringBodyGo (cs.length + 1) cs acc

/-- Skip one arbitrary JSON value (`string`, `object`, `array`, `number`, `bool`, `null`) respecting quotes & escapes. -/
private def skipJsonValue (input : List Char) : Option (List Char) := Id.run do
  let cs0 := skipWsChars input
  match cs0 with
  | [] => return none
  | '\"' :: strRest =>
    return (parseJsonStringBody strRest []).map (·.2)
  | '{' :: objRest =>
    let mut cs := objRest
    let mut depth : Nat := 1
    let mut inStr := false
    let mut esc := false
    while depth > 0 do
      match cs with
      | [] => return none
      | c :: tail =>
        cs := tail
        if inStr then
          if esc then esc := false
          else if c == '\\' then esc := true
          else if c == '\"' then inStr := false
        else
          if c == '\"' then inStr := true
          else if c == '{' then depth := depth + 1
          else if c == '}' then depth := depth - 1
    return some cs
  | '[' :: arrRest =>
    let mut cs := arrRest
    let mut depth : Nat := 1
    let mut inStr := false
    let mut esc := false
    while depth > 0 do
      match cs with
      | [] => return none
      | c :: tail =>
        cs := tail
        if inStr then
          if esc then esc := false
          else if c == '\\' then esc := true
          else if c == '\"' then inStr := false
        else
          if c == '\"' then inStr := true
          else if c == '[' then depth := depth + 1
          else if c == ']' then depth := depth - 1
    return some cs
  | _ =>
    let mut cs := cs0
    let mut consumed := false
    let mut stop := false
    while !stop do
      match cs with
      | [] => stop := true
      | c :: tail =>
        if c == ',' || c == '}' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == '\t' then
          stop := true
        else
          consumed := true
          cs := tail
    return if consumed then some cs else none

/-- Parse one JSON `{ "role": "...", "content": "...", "reasoning_content": "..." }` message object
    with full string-boundary awareness (keys inside string values are never misread as fields). -/
private def parseOneChatMessageObj (input : List Char) : Option (ChatMessage × List Char) := Id.run do
  match skipWsChars input with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut role? : Option String := none
    let mut content : String := ""
    let mut reasoning : String := ""
    match cs with
    | '}' :: _ => return none
    | _ => pure ()
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return none
      let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
      let ':' :: afterColon := skipWsChars afterKey | return none
      let valStart := skipWsChars afterColon
      if key == "role" then
        let '\"' :: rBody := valStart | return none
        let some (rStr, afterVal) := parseJsonStringBody rBody [] | return none
        role? := some rStr
        cs := afterVal
      else if key == "content" then
        match valStart with
        | '\"' :: cBody =>
          let some (cStr, afterVal) := parseJsonStringBody cBody [] | return none
          content := cStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "reasoning_content" then
        match valStart with
        | '\"' :: rcBody =>
          let some (rcStr, afterVal) := parseJsonStringBody rcBody [] | return none
          reasoning := rcStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else
        let some afterVal := skipJsonValue valStart | return none
        cs := afterVal
      match skipWsChars cs with
      | ',' :: nextField => cs := nextField
      | '}' :: afterObj =>
        return role?.map fun r => ({ role := r, content := content, reasoningContent := reasoning }, afterObj)
      | _ => return none
    return none
  | _ => return none

/-- Extract `[{"role":"...","content":"..."}]` from an OpenAI chat request JSON body,
    scanning top-level object keys with full quote/escape/nesting awareness. -/
def parseChatMessagesJson (body : String) : List ChatMessage := Id.run do
  match skipWsChars body.toList with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      match cs with
      | '}' :: _ => return []
      | '\"' :: keyBody =>
        let some (key, afterKey) := parseJsonStringBody keyBody [] | return []
        let ':' :: afterColon := skipWsChars afterKey | return []
        let valStart := skipWsChars afterColon
        if key == "messages" then
          let '[' :: arrStart := valStart | return []
          let mut arrCs := skipWsChars arrStart
          match arrCs with
          | ']' :: _ => return []
          | _ => pure ()
          let mut msgs : Array ChatMessage := #[]
          let mut arrFuel := arrCs.length + 1
          while arrFuel > 0 do
            arrFuel := arrFuel - 1
            match parseOneChatMessageObj arrCs with
            | some (m, afterMsg) =>
              msgs := msgs.push m
              match skipWsChars afterMsg with
              | ',' :: nextElem => arrCs := nextElem
              | ']' :: _ => return msgs.toList
              | _ => return msgs.toList
            | none =>
              let some afterElem := skipJsonValue arrCs | return msgs.toList
              match skipWsChars afterElem with
              | ',' :: nextElem => arrCs := nextElem
              | ']' :: _ => return msgs.toList
              | _ => return msgs.toList
          return msgs.toList
        else
          let some afterVal := skipJsonValue valStart | return []
          match skipWsChars afterVal with
          | ',' :: nextKey => cs := nextKey
          | _ => return []
      | _ => return []
    return []
  | _ => return []

end LeanInfer.Host
