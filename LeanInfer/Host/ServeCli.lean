import LeanInfer.Host.Serve

/-!
# `linfer-serve`

`linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N]
  [--cdsp | --cdsp-uri URI]`

Binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. `--max-requests 0` runs
continuously as a daemon across idle polls; a positive count stops after serving that many
connections (or after a 5 s idle accept timeout). `--cdsp` / `--cdsp-uri` probe the unsigned-PD
skel once at startup and publish the receipt on `/health`; a missing `libcdsprpc.so` logs a
warning and continues with `cdspProbe := none`. `--self-check` dispatches `/health` in process
(no CDSP probe) and exits.
-/

namespace LeanInfer.Host.ServeCli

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
  "Usage: linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N] [--cdsp | --cdsp-uri URI] [--tokenizer PATH] [--self-check]"

/-- Open, probe, and close. The handle is closed if the probe throws. A missing library or a
    failed probe logs a warning and returns `none`. -/
def probeCdspOnce (uri : String) : IO (Option CdspProbeReceipt) := do
  let opened ← try
    pure (some (← openCdsp uri))
  catch e =>
    IO.eprintln s!"[linfer-serve] WARNING: CDSP probe failed ({e}); continuing without cdsp_ready"
    pure none
  match opened with
  | none => return none
  | some h =>
    try
      let r ← probeCdsp h
      return some r
    catch e =>
      IO.eprintln s!"[linfer-serve] WARNING: CDSP probe failed ({e}); continuing without cdsp_ready"
      return none
    finally
      try
        closeCdsp h
      catch _ =>
        pure ()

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
  let cdspUri ← match argValue? args "--cdsp-uri" with
    | some (some u) => pure (some u)
    | some none =>
      IO.eprintln "[linfer-serve] --cdsp-uri needs a value"
      return 1
    | none =>
      pure (if args.contains "--cdsp" then some defaultCdspUri else none)
  let probe ← match cdspUri with
    | some uri => probeCdspOnce uri
    | none => pure none
  let tok? ← match argValue? args "--tokenizer" with
    | some (some p) =>
      try
        pure (some (← loadQwen4Tokenizer p))
      catch e =>
        IO.eprintln s!"[linfer-serve] failed to load tokenizer '{p}': {e}"
        return 1
    | some none =>
      IO.eprintln "[linfer-serve] --tokenizer needs a path"
      return 1
    | none => pure none
  let host ← match argValue? args "--host" with
    | some (some h) => pure h
    | some none =>
      IO.eprintln "[linfer-serve] --host needs a value"
      return 1
    | none => pure "127.0.0.1"
  let port ← match argNat? args "--port" 8090 with
    | .ok n => pure n
    | .error msg =>
      IO.eprintln msg
      return 1
  let width ← match argNat? args "--mtp-width" 8 with
    | .ok n => pure n
    | .error msg =>
      IO.eprintln msg
      return 1
  let entries ← match argNat? args "--prefix-entries" 0 with
    | .ok n => pure n
    | .error msg =>
      IO.eprintln msg
      return 1
  let maxReq ← match argNat? args "--max-requests" 0 with
    | .ok n => pure n
    | .error msg =>
      IO.eprintln msg
      return 1
  if port > 65535 then
    IO.eprintln "[linfer-serve] port out of range"
    return 1
  if width < 1 || width > 8 then
    IO.eprintln "[linfer-serve] mtp-width must be between 1 and 8"
    return 1
  IO.println s!"[linfer-serve] {host}:{port} model={serveModelId} mtp_width={width}"
  try
    let bound ← serveBound host port.toUInt16
      { prefixEntries := entries, mtpWidth := width, cdspProbe := probe, tokenizer := tok? } maxReq
    IO.println s!"[linfer-serve] served on {bound}"
    return 0
  catch e =>
    IO.eprintln s!"[linfer-serve] ERROR: {e}"
    return 1

end LeanInfer.Host.ServeCli

/-- Entry point for `linfer-serve` (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 :=
  LeanInfer.Host.ServeCli.main args
