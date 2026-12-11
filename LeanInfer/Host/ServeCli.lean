import LeanInfer.Host.Serve

/-!
# `linfer-serve`

`linfer-serve [--host H] [--port N] [--mtp-width W] [--prefix-entries N] [--max-requests N]`

Binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. `--max-requests 0` serves until
an accept times out. `--self-check` dispatches `/health` in process and exits.
-/

namespace LeanInfer.Host.ServeCli

open LeanInfer.Host

def argValue (args : List String) (flag : String) (default : String) : String :=
  match args with
  | [] => default
  | f :: v :: rest => if f == flag then v else argValue (v :: rest) flag default
  | f :: rest => if f == flag then default else argValue rest flag default

def argNat (args : List String) (flag : String) (default : Nat) : Nat :=
  (argValue args flag (toString default)).toNat!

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
  let host := argValue args "--host" "127.0.0.1"
  let port := argNat args "--port" 8090
  let width := argNat args "--mtp-width" 8
  let entries := argNat args "--prefix-entries" 0
  let maxReq := argNat args "--max-requests" 0
  if port > 65535 then
    IO.eprintln "[linfer-serve] port out of range"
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
