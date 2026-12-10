import LeanInfer.Contracts.Doorbell
import LeanInfer.Host.EngramIo

/-!
# Host doorbell session

`DoorbellSession` is the only writer of a `DoorbellState`. Every call runs the verified transition
(`submitStep`, `completeStep`, `requestShutdown`, `ackShutdown`) and commits the new state only when
that transition accepts. `DoorbellTransport` is the plug point for the future FastRPC `rpcmem`
mapping; `mkLoopbackTransport` is an in-memory stand-in so the session can be tested with no
Hexagon SDK and no new C.
-/

namespace LeanInfer.Host

open LeanInfer.Contracts

/-- What a transport must do. `submit` publishes `cmd` at `hostSeq`; `complete` reads the CDSP's
    reply for that sequence; `shutdown` asks the CDSP to acknowledge stop. Implementations must not
    touch `DoorbellState`: the session owns it. -/
structure DoorbellTransport where
  submit   : StepCmd → Nat → IO Unit
  complete : Nat → IO StepCompletion
  shutdown : IO Unit

/-- Session: fixed config, the slot, and the transport behind it.

    Single-owner and non-reentrant: one thread calls `submitStep`, `awaitStep`,
    `runStepWithEngramPrefetch` and `close`. Overlapping calls race on `state`. -/
structure DoorbellSession where
  cfg       : DoorbellConfig
  state     : IO.Ref DoorbellState
  transport : DoorbellTransport

/-- Error raised when a transition refuses the current slot. -/
def doorbellError (msg : String) : IO.Error :=
  IO.userError s!"CdspDoorbell: {msg}"

/-- Open a session on `transport`. Refuses a config that fails `DoorbellConfig.valid`. -/
def DoorbellSession.open (cfg : DoorbellConfig) (transport : DoorbellTransport) :
    IO DoorbellSession := do
  if !decide cfg.valid then
    throw (doorbellError "config rejected")
  let state ← IO.mkRef DoorbellState.init
  return { cfg := cfg, state := state, transport := transport }

/-- Current slot. -/
def DoorbellSession.read (sess : DoorbellSession) : IO DoorbellState :=
  sess.state.get

/-- Post `cmd` and publish it. The slot moves to `inFlight` only when `submitStep` accepts;
    a refusal leaves the slot unchanged and publishes nothing. -/
def DoorbellSession.submitStep (sess : DoorbellSession) (cmd : StepCmd) : IO DoorbellState := do
  let s ← sess.state.get
  match LeanInfer.Contracts.submitStep sess.cfg s cmd with
  | none => throw (doorbellError "submit rejected")
  | some s' =>
    sess.state.set s'
    try
      sess.transport.submit cmd s'.hostSeq
      return s'
    catch e =>
      sess.state.set s
      throw e

/-- Block until the CDSP replies to the outstanding step, then retire it.

    Legal in `.inFlight`, and in `.draining` while `hostSeq = cdspSeq + 1`. `completeStep` is
    committed before a non-zero `status` is reported, so a DSP error still retires the slot.
    A reply `completeStep` refuses leaves the slot unchanged. -/
def DoorbellSession.awaitStep (sess : DoorbellSession) : IO (StepCompletion × DoorbellState) := do
  let s ← sess.state.get
  let awaiting := s.phase == .inFlight || (s.phase == .draining && s.hostSeq == s.cdspSeq + 1)
  if !awaiting then
    throw (doorbellError "await with nothing in flight")
  let done ← sess.transport.complete s.hostSeq
  match LeanInfer.Contracts.completeStep s done with
  | none => throw (doorbellError s!"completion seq {done.seq} rejected")
  | some s' =>
    sess.state.set s'
    if done.status != 0 then
      throw (doorbellError s!"CDSP step failed (status {done.status})")
    return (done, s')

/-- Overlap one Engram prefetch with one doorbell step.

`prefetchAsync` starts the `O_DIRECT` reads on a background thread; the step is posted only after
that task exists, and the rows are awaited before the CDSP reply is collected. The prefetch is
waited on the error path too, so a rejected submit cannot leave the task running past `close`. -/
def DoorbellSession.runStepWithEngramPrefetch (sess : DoorbellSession) (sh : EngramShard)
    (rows : Array (Nat × Nat)) (maxWorkers : Nat) (cmd : StepCmd) :
    IO (Array ByteArray × StepCompletion) := do
  let task ← sh.prefetchAsync rows maxWorkers
  try
    discard <| sess.submitStep cmd
  catch e =>
    discard <| IO.wait task
    throw e
  let rows ← match ← IO.wait task with
    | .ok rs => pure rs
    | .error e =>
      try
        discard <| sess.awaitStep
      catch _ =>
        pure ()
      throw e
  let (done, _) ← sess.awaitStep
  return (rows, done)

/-- Stop the session.

    `.inFlight` moves to `.draining`, retires the outstanding step, then shuts the transport down.
    `.draining` retires a still-open step the same way. `.idle` shuts the transport down with the
    slot untouched. `.stopped` is committed only after `transport.shutdown` returns, so a failed
    shutdown leaves `.idle` or a quiescent `.draining` and can be retried. -/
def DoorbellSession.close (sess : DoorbellSession) : IO DoorbellState := do
  let s ← sess.state.get
  match s.phase with
  | .inFlight =>
    match LeanInfer.Contracts.requestShutdown s with
    | none => throw (doorbellError "shutdown rejected")
    | some sDrain =>
      sess.state.set sDrain
      discard <| sess.awaitStep
      sess.transport.shutdown
      let sAfter ← sess.state.get
      match LeanInfer.Contracts.ackShutdown sAfter with
      | none => throw (doorbellError "shutdown ack rejected")
      | some sStop =>
        sess.state.set sStop
        return sStop
  | .idle =>
    sess.transport.shutdown
    let sNow ← sess.state.get
    match LeanInfer.Contracts.requestShutdown sNow with
    | none => throw (doorbellError "shutdown rejected")
    | some sStop =>
      sess.state.set sStop
      return sStop
  | .draining =>
    if s.hostSeq == s.cdspSeq + 1 then
      discard <| sess.awaitStep
    sess.transport.shutdown
    let sAfter ← sess.state.get
    match LeanInfer.Contracts.ackShutdown sAfter with
    | none => throw (doorbellError "shutdown ack rejected")
    | some sStop =>
      sess.state.set sStop
      return sStop
  | .stopped => throw (doorbellError "shutdown rejected")

/-- In-memory transport. `submit` records the command; `complete` replies with that command's
    sequence and `status = 0` unless shutdown has already run, in which case it refuses.
    `shutdown` drops the posted command and marks the transport stopped. No FastRPC, no C. -/
def mkLoopbackTransport : IO DoorbellTransport := do
  let posted : IO.Ref (Option (StepCmd × Nat)) ← IO.mkRef none
  let stopped : IO.Ref Bool ← IO.mkRef false
  return {
    submit := fun cmd seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      posted.set (some (cmd, seq))
    complete := fun seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      match (← posted.get) with
      | some (cmd, postedSeq) =>
        if postedSeq != seq then
          throw (doorbellError s!"loopback seq {postedSeq} ≠ {seq}")
        posted.set none
        return { seq := seq, status := 0, tokensEmitted := cmd.batchTokens }
      | none => throw (doorbellError "loopback has nothing posted")
    shutdown := do
      posted.set none
      stopped.set true
  }

end LeanInfer.Host
