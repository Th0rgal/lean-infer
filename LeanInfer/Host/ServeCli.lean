import LeanInfer.Host.Serve

/-!
# `linfer-serve`

`linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N]
  [--cdsp | --cdsp-uri URI] [--tokenizer PATH] [--model PATH.linfer] [--engram PATH.hqpage]
  [--paged-moe | --page-expert-banks] [--preload-limit-mib N [--expert-cache-mib N]] [--op-profile NEW_FILE]
  [--ppl-eval TEXT_PATH [--ppl-max-tokens N] [--ppl-window N] [--ppl-trace NEW_DIR]]
  [--tune-out RECEIPTS.json [--tune-tokens N] [--tune-prompt TEXT_PATH]] [--self-check]`

Binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. When `--model` is supplied, opens
the `.linfer` v2 container via `O_DIRECT` (`0 MB` page cache), keeps any live `--cdsp` FastRPC
handle open for zero-copy `rpcmem` CDSP dispatch, and runs real 40-layer + Engram + `blk.40` MTP
inference (or `--ppl-eval` / `--tune-out` one-shot evaluation campaigns).
Models with PLE require `--engram` for every mode.
-/

namespace LeanInfer.Host.ServeCli

open LeanInfer.Contracts
open LeanInfer.Host

/-- Value after `flag`, or `none` when the flag is absent. `some none` when the flag is present
    but has no value (end of args, or the next token is another `--` flag). -/
def argValue? (args : List String) (flag : String) : Option (Option String) :=
  match args with
  | [] => none
  | f :: rest =>
    if f == flag then
      match rest with
      | [] => some none
      | v :: _ =>
        if v.startsWith "--" then some none else some (some v)
    else
      argValue? rest flag

/-- Optional `--flag PATH` parser returning `.ok (Option String)` or `.error msg`. -/
def optStringArg (args : List String) (flag : String) : Except String (Option String) :=
  match argValue? args flag with
  | none => .ok none
  | some none => .error s!"[linfer-serve] {flag} needs a value"
  | some (some v) => .ok (some v)

/-- Natural after `flag`. Absent uses `default`. A missing or non-numeric value is an error. -/
def argNat? (args : List String) (flag : String) (default : Nat) : Except String Nat :=
  match argValue? args flag with
  | none => .ok default
  | some none => .error s!"[linfer-serve] {flag} needs a number"
  | some (some v) =>
    match v.toNat? with
    | some n => .ok n
    | none => .error s!"[linfer-serve] {flag} is not a number: {v}"

/-- Default unsigned-PD skel URI (`--cdsp`). -/
def defaultCdspUri : String :=
  "file:///liblinfer_cdsp_skel.so?linfer_cdsp_skel_handle_invoke&_modver=1.0&_dom=cdsp"

def usage : String :=
  "Usage: linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N] " ++
  "[--cdsp | --cdsp-uri URI] [--tokenizer PATH] [--model PATH] [--engram PATH] " ++
  "[--paged-moe | --page-expert-banks] [--preload-limit-mib N [--expert-cache-mib N]] " ++
  "[--op-profile NEW_FILE] [--ppl-eval TEXT_PATH [--ppl-max-tokens N] [--ppl-window N] [--ppl-trace NEW_DIR]] " ++
  "[--tune-out RECEIPTS.json [--tune-tokens N] [--tune-prompt TEXT_PATH]] [--self-check]\n" ++
  "--page-expert-banks requires --preload-limit-mib N.\n" ++
  "Qwen4-35B-A3B requires --engram PATH.hqpage (full 20B shard)."

/-- Open and probe CDSP. If `keepOpen = true`, returns `(some handle, some receipt)` so the runtime
    can dispatch GEMMs on that live session; otherwise closes the handle after probing. -/
def openAndProbeCdsp (uri : String) (keepOpen : Bool) : IO (Option CdspHandle × Option CdspProbeReceipt) := do
  let opened ← try
    pure (some (← openCdsp uri))
  catch e =>
    IO.eprintln s!"[linfer-serve] WARNING: CDSP open failed ({e}); continuing without cdsp_ready"
    pure none
  match opened with
  | none => return (none, none)
  | some h =>
    try
      let r ← probeCdsp h
      if keepOpen && cdspReady r then
        return (some h, some r)
      else
        try closeCdsp h catch _ => pure ()
        return (none, some r)
    catch e =>
      IO.eprintln s!"[linfer-serve] WARNING: CDSP probe failed ({e}); continuing without cdsp_ready"
      try closeCdsp h catch _ => pure ()
      return (none, none)

/-- In-process check: `/health` is 200 and names the model. -/
def selfCheck : IO UInt32 := do
  let req : LeanSys.Http.HttpRequest := {
    method := "GET", path := "/health", headers := #[], contentLength := 0,
    authBearer := none, bodySlice := LeanSys.Posix.ByteSlice.ofString "" }
  let resp ← dispatchServe { prefixEntries := 0, mtpWidth := 8 } req
  let body := String.fromUTF8! resp.body
  if resp.status == 200 && (body.splitOn serveModelId).length > 1 then
    IO.println "[linfer-serve] self-check PASS"
    return 0
  else
    IO.eprintln s!"[linfer-serve] self-check FAIL status={resp.status} body={body}"
    return 1

def main (args : List String) : IO UInt32 := do
  if args.contains "--help" || args.contains "-h" then
    IO.println usage
    return 0
  if args.contains "--self-check" then
    return (← selfCheck)
  let cdspUri ← match optStringArg args "--cdsp-uri" with
    | .ok (some u) => pure (some u)
    | .ok none => pure (if args.contains "--cdsp" then some defaultCdspUri else none)
    | .error msg => IO.eprintln msg; return 1
  let tokPath? ← match optStringArg args "--tokenizer" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  let modelPath? ← match optStringArg args "--model" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  let engramPath? ← match optStringArg args "--engram" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  let pplPath? ← match optStringArg args "--ppl-eval" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  let tuneOut? ← match optStringArg args "--tune-out" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  let tunePrompt? ← match optStringArg args "--tune-prompt" with
    | .ok v => pure v
    | .error msg => IO.eprintln msg; return 1
  if tunePrompt?.isSome && (tuneOut?.isNone || tokPath?.isNone) then
    IO.eprintln "[linfer-serve] --tune-prompt requires --tune-out and --tokenizer"; return 1
  if tuneOut?.isSome && pplPath?.isSome then
    IO.eprintln "[linfer-serve] choose one evaluation mode"; return 1
  let pagedMoe := args.contains "--paged-moe"
  let pageFlag := "--page-expert-banks"
  let pageExpertBanks := args.contains pageFlag
  if args.count pageFlag > 1 || args.any (·.startsWith (pageFlag ++ "=")) then
    IO.eprintln "[linfer-serve] use --page-expert-banks once without a value"
    return 1
  let limitFlag := "--preload-limit-mib"
  if args.count limitFlag > 1 || args.any (·.startsWith (limitFlag ++ "=")) then
    IO.eprintln "[linfer-serve] use --preload-limit-mib N once"
    return 1
  let preloadLimitMiB ← match argNat? args limitFlag 0 with
    | .ok n => pure (if args.contains limitFlag then some n else none)
    | .error msg => IO.eprintln msg; return 1
  if pageExpertBanks && (pagedMoe || preloadLimitMiB.isNone) then
    IO.eprintln "[linfer-serve] --page-expert-banks requires --preload-limit-mib and excludes --paged-moe"
    return 1
  let cacheFlag := "--expert-cache-mib"
  if args.count cacheFlag > 1 || args.any (·.startsWith (cacheFlag ++ "=")) then
    IO.eprintln "[linfer-serve] use --expert-cache-mib N once"
    return 1
  let cacheMiB ← match argNat? args cacheFlag 0 with
    | .ok n => pure n
    | .error msg => IO.eprintln msg; return 1
  if cacheMiB > 0 && preloadLimitMiB.isNone then
    IO.eprintln "[linfer-serve] --expert-cache-mib requires --preload-limit-mib"
    return 1
  let host ← match optStringArg args "--host" with
    | .ok (some h) => pure h
    | .ok none => pure "127.0.0.1"
    | .error msg => IO.eprintln msg; return 1
  let port ← match argNat? args "--port" 8090 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let width ← match argNat? args "--mtp-width" 8 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let entries ← match argNat? args "--prefix-entries" 0 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let maxReq ← match argNat? args "--max-requests" 0 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let pplMaxTok ← match argNat? args "--ppl-max-tokens" 0 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let pplWin ← match argNat? args "--ppl-window" 512 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1
  let traceDir ← match optStringArg args "--ppl-trace" with
    | .ok v => pure (v.map System.FilePath.mk)
    | .error msg => IO.eprintln msg; return 1
  if traceDir.isSome && (pplPath?.isNone || tuneOut?.isSome || pplWin < 64 ||
      pplMaxTok < pplWin || pplMaxTok % pplWin != 0 || args.count "--ppl-trace" != 1) then
    IO.eprintln "[linfer-serve] use --ppl-trace once with --ppl-eval and an explicit whole-window --ppl-max-tokens"
    return 1
  let tuneTok ← match argNat? args "--tune-tokens" 16 with
    | .ok n => pure n | .error msg => IO.eprintln msg; return 1

  if port > 65535 then
    IO.eprintln "[linfer-serve] port out of range"; return 1
  if width < 1 || width > 8 then
    IO.eprintln "[linfer-serve] mtp-width must be between 1 and 8"; return 1
  if (pplPath?.isSome || tuneOut?.isSome) && modelPath?.isNone then
    IO.eprintln "[linfer-serve] --ppl-eval / --tune-out requires --model"; return 1

  let profileFlag := "--op-profile"
  let profilePath? ← match optStringArg args profileFlag with
    | .ok v => pure (v.map System.FilePath.mk)
    | .error msg => IO.eprintln msg; return 1
  if args.count profileFlag > 1 || args.any (·.startsWith (profileFlag ++ "=")) then
    IO.eprintln "[linfer-serve] use --op-profile NEW_FILE once"; return 1
  let profile? ← match profilePath? with
    | none => pure none
    | some path =>
      if modelPath?.isNone || tuneOut?.isSome || (pplPath?.isNone && maxReq == 0) then
        IO.eprintln "[linfer-serve] --op-profile requires --model and --ppl-eval or positive --max-requests, without --tune-out"
        return 1
      if path.toString.isEmpty || (← path.pathExists) then
        IO.eprintln "[linfer-serve] --op-profile requires a new file"; return 1
      pure (some (← OpProfile.create))
  let saveProfile : IO Unit := do
    if let some profile := profile? then
      if let some path := profilePath? then profile.writeNew path

  let tok? ← match tokPath? with
    | some p =>
      try pure (some (← loadQwen4Tokenizer p))
      catch e => IO.eprintln s!"[linfer-serve] failed to load tokenizer '{p}': {e}"; return 1
    | none => pure none

  let (cdspHandle?, probe?) ← match cdspUri with
    | some uri => openAndProbeCdsp uri modelPath?.isSome
    | none => pure (none, none)

  try
    if tuneOut?.isSome && cdspUri.isSome && cdspHandle?.isNone then
      IO.eprintln "[linfer-serve] cannot tune requested CDSP backend without a successful probe"
      return 1
    let rt? ← match modelPath? with
      | none => pure none
      | some mp =>
        let h64 := match cdspHandle? with | some h => h.h64 | none => 0
        IO.println s!"[linfer-serve] loading model={mp} engram={engramPath?.getD "none"} paged_moe={pagedMoe} cdsp_h64={h64}"
        let rt ← Qwen4Runtime.openModel mp engramPath? h64 pagedMoe preloadLimitMiB cacheMiB pageExpertBanks
        IO.println s!"[linfer-serve] loaded layers={rt.dims.numLayers} hidden={rt.dims.hiddenDim} vocab={rt.dims.vocabSize} mtp={rt.hasMtp}"
        pure (some { rt with profile? })

    try
      if let some pplPath := pplPath? then
        let some rt := rt? | return 1
        let some tok := tok? | do
          IO.eprintln "[linfer-serve] --ppl-eval requires --tokenizer"
          return 1
        let rawText ← IO.FS.readFile pplPath
        let allIds := (encodeSegment tok rawText false).map (·.toNat)
        let evalIds := if pplMaxTok > 1 && allIds.size > pplMaxTok then allIds.extract 0 pplMaxTok else allIds
        if traceDir.isSome && evalIds.size != pplMaxTok then
          throw (IO.userError "PPL trace input shorter than requested token count")
        let t0 ← IO.monoMsNow
        let ppl ← rt.evalPerplexity evalIds 64 pplWin traceDir
        let t1 ← IO.monoMsNow
        IO.println s!"[linfer-serve] PPL={ppl} tokens={evalIds.size} window={pplWin} elapsed_ms={t1 - t0}"
        saveProfile
        return 0

      if let some outJsonPath := tuneOut? then
        let some rt := rt? | return 1
        let promptIds : Array UInt32 ← match tok?, tunePrompt? with
          | some tok, some path => do
            let ids := encodeSegment tok (← IO.FS.readFile path) false
            if ids.size < 512 then throw (IO.userError "--tune-prompt requires at least 512 tokens")
            pure (ids.extract 0 512)
          | some tok, none => pure (encodeChatMessages tok [{ role := "user", content := "Explain formal verification in Lean 4." }] false "high")
          | none, _ => pure #[1, 2, 3, 4]
        let campaign ← rt.runLiveTuneCampaign promptIds tuneTok
        IO.FS.writeFile outJsonPath (campaign.toJson ++ "\n")
        match selectBestReceipt campaign with
        | some best =>
          IO.println s!"[linfer-serve] tune-out wrote {outJsonPath} valid={campaign.validBool} best_run={best.runId} mtp={best.mtpWidth} chunk={best.chunkTokens} tps={best.effectiveTokPerSec}"
          return 0
        | none =>
          IO.eprintln s!"[linfer-serve] tune-out wrote {outJsonPath} but no run passed safety gate"
          return 1

      IO.println s!"[linfer-serve] {host}:{port} model={serveModelId} mtp_width={width} model_ready={rt?.isSome}"
      let bound ← serveBound host port.toUInt16
        { prefixEntries := entries, mtpWidth := width, cdspProbe := probe?, tokenizer := tok?, runtime := rt? } maxReq
      IO.println s!"[linfer-serve] served on {bound}"
      saveProfile
      return 0
    finally
      if let some rt := rt? then
        rt.close
  catch e =>
    IO.eprintln s!"[linfer-serve] ERROR: {e}"
    return 1
  finally
    if let some h := cdspHandle? then
      try closeCdsp h catch _ => pure ()

end LeanInfer.Host.ServeCli

/-- Entry point for `linfer-serve` (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 :=
  LeanInfer.Host.ServeCli.main args
