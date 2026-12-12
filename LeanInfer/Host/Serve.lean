import LeanInfer.Contracts.MtpTree
import LeanInfer.Contracts.TuneReceipts
import LeanInfer.Host.CdspFastrpc
import LeanInfer.Host.PrefixCache
import LeanInfer.Host.Tokenizer
import LeanSys.Http
import LeanSys.Posix

/-!
# `linfer serve`

OpenAI-compatible HTTP over `LeanSys.Http`. `GET /health` and `GET /v1/models` describe the
Qwen4 35B-A3B linfer build. `POST /v1/chat/completions` returns either one JSON object or an
SSE stream. With no weights loaded the decode loop is the deterministic MTP loopback
(`oracleNext` of the committed tokens, tree width `1..8`); a real CDSP completion replaces
`decodeTokens` and leaves the HTTP and SSE bytes unchanged.
-/

namespace LeanInfer.Host

open LeanInfer.Contracts
open LeanSys.Http
open LeanSys.Posix

def serveModelId : String := "qwen4-35b-a3b-linfer"

def serveAliases : List String := ["qwen4-35b-a3b", "qwen4-35b-a3b-engram"]

/-- Loopback next token. Same recurrence the CPU MTP oracle uses. -/
def loopbackNext (history : List Nat) : Nat :=
  match history.reverse.head? with
  | none => 1
  | some last => (last * 3 + history.length) % 17 + 1

/-- `count` loopback tokens. `history` is what has already been committed. -/
def loopbackTokens (history : List Nat) (count : Nat) : List Nat :=
  let rec go (fuel : Nat) (acc : List Nat) : List Nat :=
    match fuel with
    | 0 => acc.reverse
    | fuel + 1 =>
      let tok := loopbackNext (history ++ acc.reverse)
      go fuel (tok :: acc)
  go count []

/-- One MTP step of width `width` (`1..8`). `history` already holds the committed tokens, and
    `draft[0]` is that anchor. The chain is `parentIdx = [0, 0, 1, …]`. Verification accepts
    every later draft and emits `width` new tokens (the accepted drafts plus the bonus). -/
def mtpStep (history : List Nat) (width : Nat) : List Nat :=
  let w := if width == 0 then 1 else min width mtpMaxTreeNodes
  let anchor := match history.reverse.head? with
    | none => loopbackNext []
    | some last => last
  let committed := history.dropLast
  let rec go (fuel i : Nat) (draft : List Nat) : List Nat :=
    match fuel with
    | 0 => draft
    | fuel + 1 =>
      if i ≥ w then draft
      else
        let seen := draft.take i
        let tok := if i == 0 then anchor else loopbackNext (committed ++ seen)
        go fuel (i + 1) (draft ++ [tok])
  let draft := go w 0 []
  let target := List.range w |>.map fun i =>
    loopbackNext (committed ++ draft.take (i + 1))
  let tree : MtpTreeSpec :=
    { nodes := w, parentIdx := List.range w |>.map fun i => if i == 0 then 0 else i - 1 }
  match verifyMtpDraft tree draft target with
  | some res => res.emittedTokens
  | none => loopbackTokens history w

/-- Decode `count` tokens, `width` at a time. The first token is `loopbackNext []`, matching
    `loopbackTokens [] count`. Each step may emit more than the remaining budget, so the result is
    sliced to `count`. -/
def decodeTokens (width count : Nat) : List Nat :=
  if count == 0 then
    []
  else
    let rec go (fuel : Nat) (history : List Nat) : List Nat :=
      match fuel with
      | 0 => history
      | fuel + 1 =>
        if history.length >= count then history
        else
          let step := mtpStep history (min width (count - history.length))
          go fuel (history ++ step)
    (go count [loopbackNext []]).take count

def jsonEscape (s : String) : String :=
  let rec go : List Char → String
    | [] => ""
    | c :: cs =>
      let piece :=
        if c == '\"' then "\\\""
        else if c == '\\' then "\\\\"
        else if c == '\n' then "\\n"
        else String.singleton c
      piece ++ go cs
  go s.toList

def joinComma (xs : List String) : String :=
  match xs with
  | [] => ""
  | [x] => x
  | x :: xs => x ++ "," ++ joinComma xs

def natListJson (xs : List Nat) : String :=
  "[" ++ joinComma (xs.map toString) ++ "]"

def modelObject (id : String) : String :=
  "{\"id\":\"" ++ jsonEscape id ++ "\",\"object\":\"model\",\"owned_by\":\"lean-infer\"}"

/-- Static server description. `cdspProbe` and `tokenizer` default to `none` so existing callers stay valid. -/
structure ServerConfig where
  prefixEntries : Nat
  mtpWidth : Nat := 8
  cdspProbe : Option CdspProbeReceipt := none
  tokenizer : Option Qwen4Tokenizer := none
  deriving Inhabited

/-- Method 0 receipt that names a live unsigned-PD skel (`LINF`, VTCM mapped, `rcSum = 0`). -/
def cdspReady (r : CdspProbeReceipt) : Bool :=
  r.magic == 0x4C494E46 && r.vtcmOk == 1 && r.rcSum == 0

def healthJson (cfg : ServerConfig) : String :=
  let aliases := joinComma (serveAliases.map fun a => "\"" ++ jsonEscape a ++ "\"")
  let ready := match cfg.cdspProbe with
    | some r => cdspReady r
    | none => false
  let hvx := match cfg.cdspProbe with
    | some r => (r.hvxUnits >>> 8).toNat
    | none => 0
  let vtcm := match cfg.cdspProbe with
    | some r => if r.vtcmOk == 1 then 8 else 0
    | none => 0
  "{\"status\":\"ok\",\"model\":\"" ++ serveModelId ++ "\",\"aliases\":[" ++ aliases ++
    "],\"backend\":\"lean-infer\",\"mtp_max_width\":" ++ toString mtpMaxTreeNodes ++
    ",\"prefix_cache_entries\":" ++ toString cfg.prefixEntries ++
    ",\"cdsp_ready\":" ++ (if ready then "true" else "false") ++
    ",\"hvx_units\":" ++ toString hvx ++
    ",\"vtcm_mb\":" ++ toString vtcm ++
    ",\"tokenizer_ready\":" ++ (if cfg.tokenizer.isSome then "true" else "false") ++ "}"

def modelsJson : String :=
  "{\"object\":\"list\",\"data\":[" ++
    joinComma ((serveModelId :: serveAliases).map modelObject) ++ "]}"

def errorJson (msg : String) : String :=
  "{\"error\":{\"message\":\"" ++ jsonEscape msg ++ "\",\"type\":\"invalid_request_error\"}}"

/-- Drop spaces, newlines, carriage returns, and tabs so `"stream" : true` still parses. -/
def stripJsonWs (s : String) : String :=
  String.ofList (s.toList.filter fun c => c != ' ' && c != '\n' && c != '\r' && c != '\t')

/-- `true` when the JSON object contains `"stream":true` with optional whitespace. -/
def jsonStreamFlag (body : String) : Bool :=
  let compact := stripJsonWs body
  (compact.splitOn "\"stream\":true").length > 1

/-- Value of the first `"max_tokens":N` field, or `default`. -/
def jsonMaxTokens (body : String) (default : Nat) : Nat := Id.run do
  let compact := stripJsonWs body
  let key := "\"max_tokens\":"
  let parts := compact.splitOn key
  match parts with
  | _ :: rest :: _ =>
    let digits := (rest.takeWhile fun c => '0' ≤ c && c ≤ '9')
    match digits.toNat? with
    | some n => n
    | none => default
  | _ => default

/-- Tokens requested for one completion. Capped at 32 so a request cannot loop. -/
def requestedTokens (body : String) : Nat :=
  let n := jsonMaxTokens body 8
  if n == 0 then 1 else min n 32

def completionTextJson (text : String) : String :=
  "{\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion\",\"model\":\"" ++ serveModelId ++
    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" ++
    jsonEscape text ++ "\"},\"finish_reason\":\"stop\"}]}"

def completionJson (tokens : List Nat) : String :=
  completionTextJson (natListJson tokens)

def sseTextChunk (piece : String) (finish : Bool) : String :=
  let finishField := if finish then ",\"finish_reason\":\"stop\"" else ""
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    serveModelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" ++
    jsonEscape piece ++ "\"}" ++ finishField ++ "}]}\n\n"

def sseChunk (tokens : List Nat) (finish : Bool) : String :=
  sseTextChunk (natListJson tokens) finish

/-- SSE body: one chunk per emitted token, then the stop chunk, then `[DONE]`. -/
def sseBody (tokens : List Nat) : String :=
  (tokens.map fun t => sseChunk [t] false).foldl (· ++ ·) "" ++
    sseChunk [] true ++
    "data: [DONE]\n\n"

def sseDecodedBody (tok : Qwen4Tokenizer) (tokens : List Nat) : String := Id.run do
  let valid := truncateAtStopToken tok tokens
  let mut pending := ByteArray.empty
  let mut chunks := ""
  for t in valid do
    let tid := t.toUInt32
    if tid < tok.firstSpecial then
      if h : tid.toNat < tok.idToBytes.size then
        pending := pending ++ tok.idToBytes[tid.toNat]
        let (ready, rem) := splitCompleteUtf8Prefix pending
        pending := rem
        if !ready.isEmpty then
          let piece := String.fromUTF8Lossy ready
          if !piece.isEmpty then
            chunks := chunks ++ sseTextChunk piece false
  if !pending.isEmpty then
    let tail := String.fromUTF8Lossy pending
    if !tail.isEmpty then
      chunks := chunks ++ sseTextChunk tail false
  return chunks ++ sseTextChunk "" true ++ "data: [DONE]\n\n"

/-- Decode up to `count` tokens seeded from `promptIds`, halting early on Qwen4 stop tokens. -/
def decodeTokensSeeded (promptIds : Array UInt32) (width count : Nat)
    (tok? : Option Qwen4Tokenizer := none) : List Nat :=
  let isStop (t : Nat) : Bool :=
    match tok? with
    | some tok => isQwen4StopToken tok t.toUInt32
    | none => t == qwen4ImEndId.toNat || t == qwen4EndOfTextId.toNat
  let rec takeUntilStop : List Nat → List Nat
    | [] => []
    | x :: xs => if isStop x then [] else x :: takeUntilStop xs
  if count == 0 then []
  else if promptIds.isEmpty then takeUntilStop (decodeTokens width count)
  else
    let seedHist := promptIds.toList.map (·.toNat)
    let first := loopbackNext seedHist
    if isStop first then []
    else
      let rec go (fuel : Nat) (gen : List Nat) : List Nat :=
        match fuel with
        | 0 => gen
        | fuel + 1 =>
          if gen.length >= count then gen
          else
            let rawStep := mtpStep (seedHist ++ gen) (min width (count - gen.length))
            let cleanStep := takeUntilStop rawStep
            if cleanStep.length < rawStep.length then
              gen ++ cleanStep
            else
              go fuel (gen ++ cleanStep)
      (go count [first]).take count

abbrev ServeState := ServerConfig

def handleRequest (state : ServeState) (req : HttpRequest) : IO HttpResponse := do
  let body := req.bodySlice.toStringLossy
  if req.method == "GET" && req.path == "/health" then
    return HttpResponse.json 200 (healthJson state)
  if req.method == "GET" && req.path == "/v1/models" then
    return HttpResponse.json 200 modelsJson
  if req.method == "POST" && req.path == "/v1/chat/completions" then
    if body.utf8ByteSize > 262144 then
      return HttpResponse.json 413 (errorJson "request body too large")
    let trimmed := body.trimAscii.toString
    if trimmed.isEmpty || !trimmed.startsWith "{" || !trimmed.endsWith "}" then
      return HttpResponse.json 400 (errorJson "malformed body")
    match state.tokenizer with
    | none =>
      let tokens := decodeTokens state.mtpWidth (requestedTokens body)
      if jsonStreamFlag body then
        return { status := 200, contentType := "text/event-stream", body := sseBody tokens |>.toUTF8 }
      else
        return HttpResponse.json 200 (completionJson tokens)
    | some tok =>
      let msgs := parseChatMessagesJson body
      let promptIds := encodeChatMessages tok msgs true "high"
      let tokens := decodeTokensSeeded promptIds state.mtpWidth (requestedTokens body) (some tok)
      if jsonStreamFlag body then
        return { status := 200, contentType := "text/event-stream", body := sseDecodedBody tok tokens |>.toUTF8 }
      else
        let text := decodeIds tok (tokens.toArray.map (·.toUInt32)) true
        return HttpResponse.json 200 (completionTextJson text)
  if req.path == "/health" || req.path == "/v1/models" || req.path == "/v1/chat/completions" then
    return HttpResponse.json 405 (errorJson "method not allowed")
  return HttpResponse.json 404 (errorJson "not found")

/-- Route table used by `dispatchRoutes`. -/
def serveRoutes (state : ServeState) : Array RouteEntry :=
  #[ { method := "GET", path := "/health", handler := handleRequest state }
   , { method := "GET", path := "/v1/models", handler := handleRequest state }
   , { method := "POST", path := "/v1/chat/completions", handler := handleRequest state } ]

/-- In-process dispatch. Unknown paths are 404; a body the parser already rejected is 400. -/
def dispatchServe (state : ServeState) (req : HttpRequest) : IO HttpResponse :=
  dispatchRoutes (serveRoutes state) req

/-- Bind `host:port` and serve. `maxRequests = 0` runs continuously as a daemon across idle poll
    timeouts (`LeanSys.Http.serveLoop` only breaks on `.eagain` when `maxRequests > 0`). A positive
    count serves up to `maxRequests` connections (5 s idle accept timeout) and returns `bound`. -/
def serveBound (host : String) (port : UInt16) (state : ServeState) (maxRequests : Nat) : IO UInt16 := do
  match ← tcpListen host port with
  | .error _ => throw (IO.userError s!"linfer-serve: bind {host}:{port} failed")
  | .ok (fd, bound) =>
    try
      let timeoutMs : UInt32 := if maxRequests == 0 then 1000 else 5000
      serveLoop fd maxRequests timeoutMs none (dispatchServe state)
      return bound
    finally
      discard <| closeFd fd

end LeanInfer.Host
