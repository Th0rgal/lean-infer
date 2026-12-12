import LeanInfer.Host.EngramIo
import LeanInfer.Host.CdspFastrpc
import LeanInfer.Host.CdspDoorbell
import LeanInfer.Host.PrefixCache
import LeanInfer.Host.Serve
import LeanInfer.Contracts.TuneReceipts

/-!
# `linfer-host-test`

Self-test of the `O_DIRECT` shim, the Engram reader and the CDSP doorbell loopback. The shard checks
read every row of a synthetic shard back through `O_DIRECT`. The doorbell checks post one step
overlapped with `EngramShard.prefetchAsync`, then reject a double-submit, a zero-token batch and a
submit after `close`.
-/

namespace LeanInfer.Host.Test

open LeanInfer.IR
open LeanInfer.Contracts

/-- Small synthetic geometry with the real page layout: 3 pages, the last one partly filled. -/
def testHook : EngramHookSpec := {
  anchorLayer := 1, numHashHeads := 2, numRows := 130, embedDim := 128,
  rowPackedBytes := 64, slotAlignBytes := 64, rowsPerPage := 60 }

def pageCount : Nat := (testHook.numRows + testHook.rowsPerPage - 1) / testHook.rowsPerPage

/-- Byte `j` of packed row `r` in the synthetic shard. -/
def rowByte (r j : Nat) : UInt8 := ((r * 31 + j * 7 + 5) % 251).toUInt8

/-- Synthetic shard image: `pageCount` pages of 4096 B, row `r` at
    `(r / rowsPerPage) * 4096 + (r % rowsPerPage) * 64`, all other bytes `0xEE`. -/
def shardImage : ByteArray := Id.run do
  let mut img := ByteArray.mk (Array.replicate (pageCount * 4096) 0xEE)
  for r in [0:testHook.numRows] do
    let base := (r / testHook.rowsPerPage) * 4096 + (r % testHook.rowsPerPage) * testHook.rowPackedBytes
    for j in [0:testHook.rowPackedBytes] do
      img := img.set! (base + j) (rowByte r j)
  return img

def expectedRow (r : Nat) : ByteArray :=
  ByteArray.mk ((List.range testHook.rowPackedBytes).map (rowByte r)).toArray

/-- `true` iff `act` raises an IO error. -/
def fails {α : Type} (act : IO α) : IO Bool := do
  try
    discard act
    return false
  catch _ =>
    return true

def check (name : String) (ok : Bool) : IO Bool := do
  IO.println s!"  [{if ok then "ok" else "FAIL"}] {name}"
  return ok

/-- Checks on an open shard (rows, prefetch, raw-read rejections). -/
def shardChecks (sh : EngramShard) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  results := results.push (← check s!"open O_DIRECT shard ({sh.fileBytes} B)" (sh.fileBytes == pageCount * 4096))
  let mut allRows := true
  for r in [0:testHook.numRows] do
    let row ← sh.readRow (r % testHook.numHashHeads) r
    if row.data != (expectedRow r).data then allRows := false
  results := results.push (← check s!"all {testHook.numRows} rows read back exactly" allRows)
  let batch := (Array.range testHook.numRows).map fun r => (r % testHook.numHashHeads, testHook.numRows - 1 - r)
  let got ← sh.prefetch batch 4
  let batchOk := got.size == batch.size &&
    (got.zip batch).all fun (b, (_, r)) => b.data == (expectedRow r).data
  results := results.push (← check "parallel prefetch (4 workers) in input order" batchOk)
  let task ← sh.prefetchAsync #[(0, 0), (1, 59), (0, 60), (1, 129)] 2
  let asyncOk ← match ← IO.wait task with
    | .ok rows => pure (rows.map (·.data) == #[0, 59, 60, 129].map (fun r => (expectedRow r).data))
    | .error _ => pure false
  results := results.push (← check "async prefetch task" asyncOk)
  let page0 ← odirectPread sh.fd 0 4096
  results := results.push (← check "raw page read is exactly 4096 B" (page0.size == 4096 && page0.get! 4095 == 0xEE))
  results := results.push (← check "misaligned offset rejected" (← fails (odirectPread sh.fd 1 4096)))
  results := results.push (← check "misaligned length rejected" (← fails (odirectPread sh.fd 0 100)))
  results := results.push (← check "zero length rejected" (← fails (odirectPread sh.fd 0 0)))
  results := results.push (← check "length over 1 MiB rejected" (← fails (odirectPread sh.fd 0 (2 * 1048576))))
  results := results.push (← check "read past EOF rejected" (← fails (odirectPread sh.fd (pageCount * 4096).toUInt64 4096)))
  results := results.push (← check "read straddling EOF rejected" (← fails (odirectPread sh.fd ((pageCount - 1) * 4096).toUInt64 8192)))
  results := results.push (← check "row out of range rejected" (← fails (sh.readRow 0 testHook.numRows)))
  results := results.push (← check "head out of range rejected" (← fails (sh.readRow testHook.numHashHeads 0)))
  return results

/-- Loopback doorbell config: the same bounds the proofs use (`doorbellCfgOk`). -/
def testDoorbellCfg : DoorbellConfig :=
  { numLayers := 40, numVaBanks := 4, bankByteCap := 64 * 1024 * 1024, engramStagingBase := 4096,
    engramStagingBytes := 1024 * 1024, maxBatchTokens := 8 }

def testStepCmd : StepCmd :=
  { layerStart := 0, layerCount := 1, batchTokens := 1, vaBankIdx := 0, vaBankOffset := 0,
    vaBankByteLen := 4096, engramByteLen := 4096 }

/-- Loopback whose completion always reports `status` and zero tokens. -/
def mkFixedStatusTransport (status : Nat) : IO DoorbellTransport := do
  let posted : IO.Ref (Option Nat) ← IO.mkRef none
  let stopped : IO.Ref Bool ← IO.mkRef false
  return {
    submit := fun _ seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      posted.set (some seq)
    complete := fun seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      match ← posted.get with
      | some postedSeq =>
        if postedSeq != seq then
          throw (doorbellError s!"loopback seq {postedSeq} ≠ {seq}")
        posted.set none
        return { seq := seq, status := status, tokensEmitted := 0 }
      | none => throw (doorbellError "loopback has nothing posted")
    shutdown := do
      posted.set none
      stopped.set true
  }

/-- Loopback whose first `shutdown` throws and whose second one stops. -/
def mkFlakyShutdownTransport : IO DoorbellTransport := do
  let posted : IO.Ref (Option (StepCmd × Nat)) ← IO.mkRef none
  let stopped : IO.Ref Bool ← IO.mkRef false
  let attempts : IO.Ref Nat ← IO.mkRef 0
  return {
    submit := fun cmd seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      posted.set (some (cmd, seq))
    complete := fun seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      match ← posted.get with
      | some (cmd, postedSeq) =>
        if postedSeq != seq then
          throw (doorbellError s!"loopback seq {postedSeq} ≠ {seq}")
        posted.set none
        return { seq := seq, status := 0, tokensEmitted := cmd.batchTokens }
      | none => throw (doorbellError "loopback has nothing posted")
    shutdown := do
      let n ← attempts.get
      attempts.set (n + 1)
      if n == 0 then
        throw (doorbellError "shutdown failed once")
      posted.set none
      stopped.set true
  }

def testStepCmdZero : StepCmd := { testStepCmd with batchTokens := 0 }

/-- Doorbell checks on an open shard: overlapped prefetch, then the rejections. -/
def doorbellChecks (sh : EngramShard) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  let transport ← mkLoopbackTransport
  let sess ← DoorbellSession.open testDoorbellCfg transport
  let rows ← sess.runStepWithEngramPrefetch sh #[(0, 0), (1, 59)] 2 testStepCmd
  let (got, done) := rows
  let rowsOk := got.size == 2 && got[0]!.data == (expectedRow 0).data && got[1]!.data == (expectedRow 59).data
  results := results.push (← check "overlapped prefetch + doorbell step" (rowsOk && done.status == 0 && done.tokensEmitted == 1))
  let after ← sess.read
  results := results.push (← check "slot idle after completion" (after.phase == .idle && after.hostSeq == 1 && after.cdspSeq == 1))
  results := results.push (← check "double-submit rejected" (← fails do
    discard <| sess.submitStep testStepCmd
    discard <| sess.submitStep testStepCmd))
  let mid ← sess.read
  results := results.push (← check "rejected double-submit leaves one step in flight" (mid.phase == .inFlight && mid.hostSeq == 2))
  let (done2, idle2) ← sess.awaitStep
  results := results.push (← check "in-flight step still completes" (done2.seq == 2 && idle2.phase == .idle))
  results := results.push (← check "zero batch rejected" (← fails (sess.submitStep testStepCmdZero)))
  let closed ← sess.close
  results := results.push (← check "clean shutdown" (closed.phase == .stopped))
  results := results.push (← check "submit after close rejected" (← fails (sess.submitStep testStepCmd)))
  let reaped ← DoorbellSession.open testDoorbellCfg (← mkLoopbackTransport)
  let prefetchFailed ← fails (reaped.runStepWithEngramPrefetch sh #[(0, testHook.numRows)] 1 testStepCmd)
  let reapedState ← reaped.read
  results := results.push (← check "prefetch failure reaped to idle"
    (prefetchFailed && reapedState.phase == .idle && reapedState.hostSeq == reapedState.cdspSeq &&
      reapedState.lastCmd?.isNone))
  let dsp ← DoorbellSession.open testDoorbellCfg (← mkFixedStatusTransport 7)
  discard <| dsp.submitStep testStepCmd
  let statusFailed ← fails dsp.awaitStep
  let dspState ← dsp.read
  results := results.push (← check "dsp status throws and returns idle"
    (statusFailed && dspState.phase == .idle && dspState.hostSeq == 1 && dspState.cdspSeq == 1 &&
      dspState.lastCmd?.isNone))
  let inflight ← DoorbellSession.open testDoorbellCfg (← mkLoopbackTransport)
  discard <| inflight.submitStep testStepCmd
  let drained ← inflight.close
  results := results.push (← check "close while in flight drains and stops"
    (drained.phase == .stopped && drained.hostSeq == 1 && drained.cdspSeq == 1 && drained.lastCmd?.isNone))
  let flaky ← DoorbellSession.open testDoorbellCfg (← mkFlakyShutdownTransport)
  let shutdownFailed ← fails flaky.close
  let retryable ← flaky.read
  let retried ← flaky.close
  results := results.push (← check "failed transport shutdown stays idle and retries"
    (shutdownFailed && retryable.phase == .idle && retried.phase == .stopped))
  return results

def prefixPage (fill : UInt8) : ByteArray :=
  ByteArray.mk (Array.replicate 4096 fill)

/-- 4 KB prefix cache: a stored page reads back through `O_DIRECT`, an overlapping write is refused. -/
def prefixCacheChecks (dir : System.FilePath) : IO (Array Bool) := do
  let path := dir / "prefix_cache.bin"
  let mut results : Array Bool := #[]
  try
    let st ← PrefixCacheStore.create path.toString (3 * 4096)
    let e0 : Contracts.PrefixCacheEntry :=
      { tokens := [1, 2], prefixHash := prefixHashOf [1, 2], offsetBytes := 0, byteLen := 4096 }
    let e1 : Contracts.PrefixCacheEntry :=
      { tokens := [1, 2, 3], prefixHash := prefixHashOf [1, 2, 3], offsetBytes := 4096, byteLen := 8192 }
    let overlap : Contracts.PrefixCacheEntry :=
      { tokens := [9], prefixHash := prefixHashOf [9], offsetBytes := 4096, byteLen := 4096 }
    let pageA := prefixPage 0xA1
    let pageB := prefixPage 0xB2
    let pageC := prefixPage 0xC3
    let data1 := pageB ++ pageC
    let st ← st.writeEntry e0 pageA
    let st ← st.writeEntry e1 data1
    let got0 ← st.readEntry e0
    let got1 ← st.readEntry e1
    results := results.push (← check "prefix cache O_DIRECT readback"
      (got0.data == pageA.data && got1.data == data1.data))
    let hit := st.lookup [1, 2, 3, 9]
    results := results.push (← check "prefix cache longest lookup" (hit == some e1))
    let short := st.lookup [1, 2, 9]
    results := results.push (← check "prefix cache shorter fallback" (short == some e0))
    results := results.push (← check "prefix cache overlap rejected" (← fails (st.writeEntry overlap (prefixPage 1))))
    results := results.push (← check "odirectPwrite unaligned offset rejected"
      (← fails (odirectPwrite st.fd 4095 pageA)))
    results := results.push (← check "odirectPwrite unaligned length rejected"
      (← fails (odirectPwrite st.fd 0 (ByteArray.mk (Array.replicate 100 1)))))
    st.close
  finally
    try IO.FS.removeFile path catch _ => pure ()
  return results

def httpReq (method path body : String) : LeanSys.Http.HttpRequest :=
  { method := method, path := path, headers := #[], contentLength := body.utf8ByteSize,
    authBearer := none, bodySlice := LeanSys.Posix.ByteSlice.ofString body }

/-- In-process OpenAI routes: health, models, one completion, one SSE stream, and the errors. -/
def serveChecks : IO (Array Bool) := do
  let state : ServeState := { prefixEntries := 2, mtpWidth := 4 }
  let mut results : Array Bool := #[]
  let health ← dispatchServe state (httpReq "GET" "/health" "")
  let healthBody := String.fromUTF8! health.body
  results := results.push (← check "GET /health" (health.status == 200 &&
    (healthBody.splitOn serveModelId).length > 1 && (healthBody.splitOn "\"prefix_cache_entries\":2").length > 1 &&
    (healthBody.splitOn "\"cdsp_ready\":false").length > 1 && (healthBody.splitOn "\"hvx_units\":0").length > 1))
  let cold := healthJson { prefixEntries := 0 }
  results := results.push (← check "healthJson without a CDSP probe" (
    (cold.splitOn "\"cdsp_ready\":false").length > 1 && (cold.splitOn "\"hvx_units\":0").length > 1 &&
    (cold.splitOn "\"status\":\"ok\"").length > 1))
  let live : CdspProbeReceipt :=
    { magic := 0x4C494E46, arch := 0x79, hvxUnits := 0x600, vtcmOk := 1,
      dmaCalls := 0, hmxCalls := 0, hvxCalls := 0, rcSum := 0 }
  let hot := healthJson { prefixEntries := 0, cdspProbe := some live }
  results := results.push (← check "healthJson with a valid CDSP receipt" (
    (hot.splitOn "\"cdsp_ready\":true").length > 1 && (hot.splitOn "\"hvx_units\":6").length > 1 &&
    (hot.splitOn "\"vtcm_mb\":8").length > 1))
  let models ← dispatchServe state (httpReq "GET" "/v1/models" "")
  results := results.push (← check "GET /v1/models" (models.status == 200 &&
    (String.fromUTF8! models.body |>.splitOn "qwen4-35b-a3b").length > 1))
  let chat ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "{\"max_tokens\":4}")
  let chatBody := String.fromUTF8! chat.body
  results := results.push (← check "POST /v1/chat/completions" (chat.status == 200 &&
    (chatBody.splitOn "chat.completion").length > 1 && (chatBody.splitOn "[1,5,1,7]").length > 1))
  let sse ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "{\"stream\":true,\"max_tokens\":2}")
  let sseBody := String.fromUTF8! sse.body
  results := results.push (← check "POST SSE stream" (sse.status == 200 &&
    sse.contentType == "text/event-stream" && (sseBody.splitOn "data: [DONE]").length > 1 &&
    (sseBody.splitOn "[1]").length > 1))
  let bad ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "not-json")
  results := results.push (← check "malformed body is 400" (bad.status == 400))
  let missing ← dispatchServe state (httpReq "GET" "/nope" "")
  results := results.push (← check "unknown path is 404" (missing.status == 404))
  let wrong ← dispatchServe state (httpReq "POST" "/health" "")
  results := results.push (← check "wrong method is 405" (wrong.status == 405))
  let mut decodeOk := true
  for w in [1, 2, 4, 8] do
    for n in [0, 1, 2, 5, 9] do
      if decodeTokens w n != loopbackTokens [] n then decodeOk := false
  results := results.push (← check "decodeTokens matches loopbackTokens" decodeOk)
  let spaced ← dispatchServe state (httpReq "POST" "/v1/chat/completions" " \n{\"max_tokens\" : 4}\n ")
  results := results.push (← check "whitespace JSON body" (spaced.status == 200 &&
    (String.fromUTF8! spaced.body |>.splitOn "[1,5,1,7]").length > 1))
  let limits : TuneGateLimits := { maxRssMiB := 2048, maxTempC := 85 }
  let tuneRun (id width chunk depth tps temp : Nat) : TuneRunReceipt :=
    { runId := id, mtpWidth := width, chunkTokens := chunk, engramPrefetchDepth := depth,
      adspSsrCount := 0, lmkdKillCount := 0, pageCacheDeltaKb := 0,
      peakRssMiB := 1024, peakTempC := temp, effectiveTokPerSec := tps }
  let campaign : TuneCampaign :=
    { limits := limits
      runs :=
        [ tuneRun 0 1 16 1 20 40
        , tuneRun 1 2 16 1 28 41
        , tuneRun 2 2 32 2 31 42
        , tuneRun 3 4 32 2 36 44
        , tuneRun 4 4 64 2 39 46
        , tuneRun 5 8 32 3 41 50
        , tuneRun 6 8 64 3 44 55
        , tuneRun 7 8 64 4 48 52
        , tuneRun 8 1 64 1 22 38
        , tuneRun 9 4 16 4 33 43
        , tuneRun 10 2 64 2 35 45 ] }
  let json := campaign.toJson
  let best := selectBestReceipt campaign
  let short : TuneCampaign := { campaign with runs := campaign.runs.dropLast }
  results := results.push (← check "11-run receipts.json and winner" (
    (json.splitOn "\"runId\":7").length > 1 && (json.splitOn "\"runId\":10").length > 1 &&
      best == some (tuneRun 7 8 64 4 48 52) &&
      !short.valid && selectBestReceipt short == none))
  return results

/-- Message of an IO failure, or `none` if it succeeds. -/
def errorText {α : Type} (act : IO α) : IO (Option String) := do
  try
    discard act
    return none
  catch e =>
    return some e.toString

/-- FastRPC negative paths: empty URI is refused before `dlopen`; a missing `libcdsprpc.so`
    (every non-Android host here) is a clean `IO.userError`, never a crash. -/
def cdspChecks : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  let empty ← errorText (openCdsp "")
  results := results.push (← check "empty CDSP URI rejected" (
    empty.any fun m => (m.splitOn "empty CDSP URI").length > 1))
  let missing ← errorText (openCdsp "file:///linfer_cdsp_skel.so")
  results := results.push (← check "missing libcdsprpc.so is a clean error" (
    missing.any fun m => (m.splitOn "libcdsprpc.so unavailable").length > 1))
  return results

/-- Tokenizer checks: synthetic `tiktoken.model` BPE min-rank merge, segment anti-injection,
    OpenAI JSON message extraction, and (when present) the real 248k-vocab Qwen4 36-token golden vector. -/
def tokenizerChecks : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  -- Synthetic tiktoken: "a"=0, "b"=1, "c"=2, " "=3, "\n"=4, "<"=5, "|"=6, ">"=7, "ab"=8, "abc"=9, "bc"=10
  let synthLines :=
    "YQ== 0\nYg== 1\nYw== 2\nIA== 3\nCg== 4\nPA== 5\nfA== 6\nPg== 7\nYWI= 8\nYWJj 9\nYmM= 10\n"
  let synthSpecials : List (String × UInt32) :=
    [("<|im_start|>", 20), ("<|im_end|>", 21), ("<think>", 22), ("</think>", 23)]
  match parseTiktokenBytes synthLines.toUTF8 synthSpecials with
  | .error e =>
    IO.eprintln s!"[tokenizerChecks] unexpected parse error: {e}"
    results := results.push (← check "synthetic tiktoken parse" false)
  | .ok tok =>
    results := results.push (← check "synthetic tiktoken parse" true)
    -- "abc": whole-piece shortcut / min-rank merge -> #[9] ("ab"=8 < "bc"=10, then "ab"+"c"="abc"=9)
    let abcIds := encodeSegment tok "abc" false
    results := results.push (← check "BPE min-rank merge on synthetic vocab" (
      abcIds == #[9] && decodeIds tok abcIds == "abc"))
    -- Anti-injection: allowSpecial=false keeps "<think>" as ordinary bytes, while allowSpecial=true emits #[22]
    let dataSeg := encodeSegment tok "<|" false
    let specSeg := encodeSegment tok "<think>" true
    let dataThink := encodeSegment tok "<think>" false
    results := results.push (← check "segment anti-injection (allowSpecial=false vs true)" (
      dataSeg == #[5, 6] && specSeg == #[22] && !dataThink.contains 22))
    let parsed := parseChatMessagesJson
      "{\"user\":\"\\\"messages\\\": []\",\"model\":\"qwen4-35b-a3b-linfer\",\"messages\":[{\"content\":\"mention \\\"role\\\": \\\"system\\\" \\u03bb \\uD83D\\uDE80\\nc\",\"role\":\"user\"}]}"
    results := results.push (← check "parseChatMessagesJson handles nested quotes, escaped field names & \\uXXXX" (
      parsed == [{ role := "user", content := "mention \"role\": \"system\" λ 🚀\nc" }]))
    -- Stop-token truncation & multi-byte UTF-8 SSE buffering
    let stopDecoded := decodeIds tok #[0, 22, 1, 21, 2] true
    let sseOut := sseDecodedBody tok [0, 22, 1, 21, 2]
    results := results.push (← check "stop-token truncation (<|im_end|>) & no trailing/empty SSE chunks" (
      stopDecoded == "ab" &&
      (sseOut.splitOn "\"content\":\"c\"").length == 1 &&
      (sseOut.splitOn "\"delta\":{\"content\":\"\"}}").length == 1))
    -- Oversized rank rejection in parseTiktokenBytes + OOB slice guard in decodeBase64Slice?
    let badRank := parseTiktokenBytes "YQ== 4000000000\n".toUTF8 []
    let oobB64 := decodeBase64Slice? "YQ==".toUTF8 0 8
    results := results.push (← check "oversized rank & OOB base64 slice cleanly rejected" (
      badRank.isOk == false && oobB64.isNone))
    let tState : ServeState := { prefixEntries := 0, mtpWidth := 2, tokenizer := some tok }
    let tHealth ← dispatchServe tState (httpReq "GET" "/health" "")
    results := results.push (← check "GET /health reports tokenizer_ready=true when loaded" (
      (String.fromUTF8! tHealth.body |>.splitOn "\"tokenizer_ready\":true").length > 1))
  let realPath : System.FilePath := "/tmp/opencode/qwen4-bf16/tiktoken.model"
  if ← realPath.pathExists then
    let qtok ← loadQwen4Tokenizer realPath
    let goldenPrompt : List ChatMessage :=
      [{ role := "user", content := "Write a Python function to merge two sorted linked lists. <think>" }]
    let got := encodeChatMessages qtok goldenPrompt true "high"
    let expected : Array UInt32 :=
      #[ 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198
       , 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140
       , 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068 ]
    if got != expected then
      IO.eprintln s!"[tokenizerChecks] golden mismatch:\n  got={got}\n  exp={expected}"
    results := results.push (← check "real Qwen4 248k tiktoken.model 36-token golden sequence" (
      qtok.idToBytes.size == 248320 && got == expected))
  return results

/-- All checks; the shard descriptor is closed even when a check throws. -/
def runOn (dir path shortPath : System.FilePath) : IO Bool := do
  let sh ← EngramShard.openPath testHook path.toString
  let mut results ← try
    let a ← shardChecks sh
    let b ← doorbellChecks sh
    pure (a ++ b)
  finally
    sh.close
  results := results.push (← check "short shard rejected at open" (← fails (EngramShard.openPath testHook shortPath.toString)))
  results := results.push (← check "missing file rejected" (← fails (EngramShard.openPath testHook (dir / "missing.bin").toString)))
  results := results ++ (← prefixCacheChecks dir)
  results := results ++ (← serveChecks)
  results := results ++ (← cdspChecks)
  results := results ++ (← tokenizerChecks)
  let passed := results.filter id |>.size
  IO.println s!"[linfer-host-test] {passed}/{results.size} checks passed"
  return passed == results.size

/-- Write the synthetic shards to `dir`, run every check, and always try to remove both files
    (a failed removal never masks the original error or skips the other file). -/
def run (dir : System.FilePath) : IO Bool := do
  let path := dir / "engram_test.bin"
  let shortPath := dir / "engram_short.bin"
  try
    IO.FS.writeBinFile path shardImage
    IO.FS.writeBinFile shortPath (shardImage.extract 0 (2 * 4096))
    runOn dir path shortPath
  finally
    for f in [path, shortPath] do
      try IO.FS.removeFile f catch _ => pure ()

end LeanInfer.Host.Test

/-- Entry point for `linfer-host-test [dir]` (default directory `/var/tmp`, which must support `O_DIRECT`). -/
def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath := match args with
    | [d] => d
    | _ => "/var/tmp"
  try
    if ← LeanInfer.Host.Test.run dir then
      IO.println "[linfer-host-test] PASS"
      return 0
    else
      IO.println "[linfer-host-test] FAIL"
      return 1
  catch e =>
    IO.eprintln s!"[linfer-host-test] ERROR: {e}"
    return 1
