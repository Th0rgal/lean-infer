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
  mask : Nat
  keys : Array ByteArray
  vals : Array UInt32
  used : Array Bool
  deriving Inhabited

namespace BpeRankMap

def emptyWithCapacity (n : Nat) : BpeRankMap := Id.run do
  let mut cap := 16
  while cap < n * 2 + 8 do
    cap := cap * 2
  return {
    mask := cap - 1
    keys := Array.replicate cap ByteArray.empty
    vals := Array.replicate cap 0
    used := Array.replicate cap false }

def insert (m : BpeRankMap) (k : ByteArray) (v : UInt32) : BpeRankMap := Id.run do
  let ⟨mask, keys0, vals0, used0⟩ := m
  if used0.isEmpty then return ⟨mask, keys0, vals0, used0⟩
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
      return ⟨mask, keys, vals, used⟩
    else if keys[idx]! == k then
      vals := vals.set! idx v
      return ⟨mask, keys, vals, used⟩
    idx := (idx + 1) &&& mask
  return ⟨mask, keys, vals, used⟩

def get? (m : BpeRankMap) (k : ByteArray) : Option UInt32 := Id.run do
  if m.used.isEmpty then return none
  let mut idx := (fnv1aBytes k).toNat &&& m.mask
  for _ in [:m.used.size] do
    if !m.used[idx]! then return none
    if m.keys[idx]! == k then return some m.vals[idx]!
    idx := (idx + 1) &&& m.mask
  return none

end BpeRankMap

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

private def b64Val (b : UInt8) : Option UInt32 :=
  if 65 ≤ b && b ≤ 90 then some (b.toUInt32 - 65)
  else if 97 ≤ b && b ≤ 122 then some (b.toUInt32 - 71)
  else if 48 ≤ b && b ≤ 57 then some (b.toUInt32 + 4)
  else if b == 43 then some 62
  else if b == 47 then some 63
  else none

/-- Decode standard padded Base64 bytes `[start, stop)` from `raw`. -/
def decodeBase64Slice? (raw : ByteArray) (start stop : Nat) : Option ByteArray := Id.run do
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
  if start ≥ stop then return none
  let mut acc : UInt32 := 0
  for i in [start:stop] do
    let b := raw.get! i
    if b < 48 || b > 57 then return none
    acc := acc * 10 + (b.toUInt32 - 48)
  return some acc

/-- Parse `tiktoken.model` raw bytes (`<base64> <rank>` per line) + attach `specials`. -/
def parseTiktokenBytes (raw : ByteArray)
    (specials : List (String × UInt32) := qwen4SpecialTokens) : Except String Qwen4Tokenizer := Id.run do
  let mut entries : Array (ByteArray × UInt32) := Array.mkEmpty 248320
  let mut maxId : UInt32 := 0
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
        | return .error s!"tiktoken.model: invalid rank near byte {pos}"
      entries := entries.push (tokBytes, rank)
      if rank > maxId then maxId := rank
    pos := lineEnd + 1
  if entries.isEmpty then
    return .error "tiktoken.model: empty vocabulary"
  let baseCount := entries.size.toUInt32
  for (_, sid) in specials do
    if sid > maxId then maxId := sid
  let vocabSize := (max maxId (baseCount + 275)).toNat + 1
  let mut idToBytes := Array.replicate vocabSize ByteArray.empty
  let mut ranks := BpeRankMap.emptyWithCapacity entries.size
  for (tb, rk) in entries do
    ranks := ranks.insert tb rk
    if rk.toNat < idToBytes.size then
      idToBytes := idToBytes.set! rk.toNat tb
  for i in [baseCount.toNat : vocabSize] do
    let placeholder := s!"<|reserved_token_{i}|>".toUTF8
    idToBytes := idToBytes.set! i placeholder
  for (s, sid) in specials do
    if sid.toNat < idToBytes.size then
      idToBytes := idToBytes.set! sid.toNat s.toUTF8
  return .ok { ranks, idToBytes, firstSpecial := baseCount, specials }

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

private def sliceToUtf8 (cs : Array Char) (start stop : Nat) : ByteArray := Id.run do
  let mut s := ""
  for k in [start:stop] do
    s := s.push (cs.getD k ' ')
  return s.toUTF8

/-- Qwen4 `pat_str` pre-tokenizer producing UTF-8 pieces. -/
def preTokenize (text : String) : Array ByteArray := Id.run do
  let cs := text.toList.toArray
  let n := cs.size
  let mut out : Array ByteArray := #[]
  let mut i : Nat := 0
  while i < n do
    let c := cs.getD i ' '
    -- 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    let cl := contractionLen cs i
    if cl > 0 then
      out := out.push (sliceToUtf8 cs i (i + cl))
      i := i + cl
    -- 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    else if isLetterOrMark c ||
        (!isCrLf c && !isDigitChar c && i + 1 < n && isLetterOrMark (cs.getD (i + 1) ' ')) then
      let mut j := if isLetterOrMark c then i + 1 else i + 2
      while j < n && isLetterOrMark (cs.getD j ' ') do
        j := j + 1
      out := out.push (sliceToUtf8 cs i j)
      i := j
    -- 3. \p{N}
    else if isDigitChar c then
      out := out.push (sliceToUtf8 cs i (i + 1))
      i := i + 1
    -- 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    else if isPunctSym c || (c == ' ' && i + 1 < n && isPunctSym (cs.getD (i + 1) ' ')) then
      let mut j := if c == ' ' then i + 2 else i + 1
      while j < n && isPunctSym (cs.getD j ' ') do
        j := j + 1
      while j < n && isCrLf (cs.getD j ' ') do
        j := j + 1
      out := out.push (sliceToUtf8 cs i j)
      i := j
    -- 5..7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
    else if isWs c then
      let mut wsEnd := i + 1
      let mut lastNl : Option Nat := if isCrLf c then some (i + 1) else none
      while wsEnd < n && isWs (cs.getD wsEnd ' ') do
        if isCrLf (cs.getD wsEnd ' ') then
          lastNl := some (wsEnd + 1)
        wsEnd := wsEnd + 1
      match lastNl with
      | some nlStop =>
        out := out.push (sliceToUtf8 cs i nlStop)
        i := nlStop
      | none =>
        if wsEnd == n then
          out := out.push (sliceToUtf8 cs i wsEnd)
          i := wsEnd
        else if wsEnd - i > 1 then
          -- \s+(?!\S) stops one whitespace char early so the trailing space joins the next word
          out := out.push (sliceToUtf8 cs i (wsEnd - 1))
          i := wsEnd - 1
        else
          out := out.push (sliceToUtf8 cs i wsEnd)
          i := wsEnd
    else
      out := out.push (sliceToUtf8 cs i (i + 1))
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

/-- Decode token IDs back to UTF-8 text (`skipSpecial = true` omits `>= firstSpecial`). -/
def decodeIds (tok : Qwen4Tokenizer) (ids : Array UInt32) (skipSpecial : Bool := false) : String := Id.run do
  let mut raw := ByteArray.empty
  for id in ids do
    if !(skipSpecial && id ≥ tok.firstSpecial) then
      if h : id.toNat < tok.idToBytes.size then
        raw := raw ++ tok.idToBytes[id.toNat]
  return String.fromUTF8Lossy raw

private def skipWsChars : List Char → List Char
  | ' ' :: cs | '\n' :: cs | '\r' :: cs | '\t' :: cs => skipWsChars cs
  | cs => cs

private def parseJsonStringBody : List Char → List Char → Option (String × List Char)
  | [], _ => none
  | '\"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | '\\' :: '\"' :: rest, acc => parseJsonStringBody rest ('\"' :: acc)
  | '\\' :: '\\' :: rest, acc => parseJsonStringBody rest ('\\' :: acc)
  | '\\' :: '/' :: rest, acc => parseJsonStringBody rest ('/' :: acc)
  | '\\' :: 'n' :: rest, acc => parseJsonStringBody rest ('\n' :: acc)
  | '\\' :: 'r' :: rest, acc => parseJsonStringBody rest ('\r' :: acc)
  | '\\' :: 't' :: rest, acc => parseJsonStringBody rest ('\t' :: acc)
  | '\\' :: _ :: rest, acc => parseJsonStringBody rest acc
  | c :: rest, acc => parseJsonStringBody rest (c :: acc)

private def extractFieldInObj (obj : String) (field : String) : Option String :=
  match obj.splitOn ("\"" ++ field ++ "\"") with
  | _ :: afterKey :: _ =>
    match skipWsChars afterKey.toList with
    | ':' :: afterColon =>
      match skipWsChars afterColon with
      | '\"' :: strBody => (parseJsonStringBody strBody []).map (·.1)
      | _ => none
    | _ => none
  | _ => none

/-- Extract `[{"role":"...","content":"..."}]` from an OpenAI chat request JSON body. -/
def parseChatMessagesJson (body : String) : List ChatMessage := Id.run do
  let parts := body.splitOn "\"messages\""
  match parts with
  | _ :: afterMsgs :: _ =>
    let mut cs := skipWsChars afterMsgs.toList
    match cs with
    | ':' :: rest => cs := skipWsChars rest
    | _ => return []
    match cs with
    | '[' :: rest => cs := rest
    | _ => return []
    let mut msgs : Array ChatMessage := #[]
    let mut cur : List Char := []
    let mut depth : Nat := 0
    let mut inStr : Bool := false
    let mut esc : Bool := false
    let mut doneArr : Bool := false
    for c in cs do
      if !doneArr then
        if inStr then
          if depth > 0 then cur := c :: cur
          if esc then esc := false
          else if c == '\\' then esc := true
          else if c == '\"' then inStr := false
        else
          if c == '\"' then
            inStr := true
            if depth > 0 then cur := c :: cur
          else if c == '{' then
            if depth > 0 then cur := c :: cur
            depth := depth + 1
          else if c == '}' then
            if depth == 1 then
              let objStr := String.ofList cur.reverse
              cur := []
              depth := 0
              if let some role := extractFieldInObj objStr "role" then
                let content := (extractFieldInObj objStr "content").getD ""
                msgs := msgs.push { role, content }
            else if depth > 1 then
              depth := depth - 1
              cur := c :: cur
          else if c == ']' && depth == 0 then
            doneArr := true
          else if depth > 0 then
            cur := c :: cur
    return msgs.toList
  | _ => return []

end LeanInfer.Host
