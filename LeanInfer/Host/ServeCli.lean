import LeanInfer.Host.Serve

/-!
# `linfer-serve`

`linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N]`

Binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. `--max-requests 0` runs
continuously as a daemon across idle polls; a positive count stops after serving that many
connections (or after a 5 s idle accept timeout). `--self-check` dispatches `/health` in process
and exits.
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

def usage : String :=
  "Usage: linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N] [--self-check]"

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
    let bound ← serveBound host port.toUInt16 { prefixEntries := entries, mtpWidth := width } maxReq
    IO.println s!"[linfer-serve] served on {bound}"
    return 0
  catch e =>
    IO.eprintln s!"[linfer-serve] ERROR: {e}"
    return 1

end LeanInfer.Host.ServeCli

/-- Entry point for `linfer-serve` (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 :=
  LeanInfer.Host.ServeCli.main args
