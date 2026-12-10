/-!
# Persistent CDSP `rpcmem` doorbell

Pure protocol between the Android host and the Hexagon CDSP. One command is in flight at a time:
the host writes a `StepCmd` into the shared `rpcmem` slot and bumps `hostSeq`; the CDSP writes a
`StepCompletion` and bumps `cdspSeq`. The FastRPC C transport is **not** part of this module: it
plugs into `DoorbellTransport` (`LeanInfer.Host.CdspDoorbell`) when the Razr and Hexagon SDK arrive.
This file imports neither `Lean` nor any proof, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- Linux / UFS page size. Staging base and length must be multiples of this. -/
def doorbellPageAlign : Nat := 4096

/-- Signed-`i32` ceiling: a VA-bank offset or a bank byte budget must stay strictly below this. -/
def doorbellI32Bound : Nat := 2 ^ 31

/-- Hard cap on tokens accepted by one doorbell step. -/
def doorbellMaxBatchCap : Nat := 8

/-- Shared-slot configuration. Every field is part of the invariant, so a bad config cannot be
    "fixed" by a later transition. -/
structure DoorbellConfig where
  /-- Number of VA banks the command may index. -/
  numVaBanks : Nat
  /-- Per-bank byte budget, `≤ 1920 MiB` and `< 2^31` (signed-`i32` safe). -/
  bankByteCap : Nat
  /-- Byte offset of the Engram staging window inside the pinned mapping. -/
  engramStagingBase : Nat
  /-- Byte length of the Engram staging window. -/
  engramStagingBytes : Nat
  /-- Maximum tokens one step may request (`≤ 8`). -/
  maxBatchTokens : Nat
  deriving Repr, DecidableEq, Inhabited

/-- `true` iff every numeric bound of `cfg` holds. -/
def DoorbellConfig.valid (cfg : DoorbellConfig) : Prop :=
  0 < cfg.numVaBanks ∧
  cfg.bankByteCap ≤ 1920 * 1024 * 1024 ∧
  cfg.bankByteCap < doorbellI32Bound ∧
  cfg.engramStagingBase % doorbellPageAlign = 0 ∧
  cfg.engramStagingBytes % doorbellPageAlign = 0 ∧
  0 < cfg.maxBatchTokens ∧
  cfg.maxBatchTokens ≤ doorbellMaxBatchCap

instance : DecidablePred DoorbellConfig.valid := fun cfg => by
  unfold DoorbellConfig.valid
  infer_instance

/-- Lifecycle of the shared slot. -/
inductive DoorbellPhase where
  | idle
  | inFlight
  | draining
  | stopped
  deriving Repr, DecidableEq, Inhabited, BEq

/-- One decode step posted by the host. -/
structure StepCmd where
  layerStart : Nat
  layerCount : Nat
  batchTokens : Nat
  vaBankIdx : Nat
  vaBankOffset : Nat
  engramByteLen : Nat
  deriving Repr, DecidableEq, Inhabited

/-- CDSP reply. `seq` must equal the `hostSeq` of the step being retired. -/
structure StepCompletion where
  seq : Nat
  status : Nat
  tokensEmitted : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Observable doorbell state. `hostSeq` is the number of steps the host has posted;
    `cdspSeq` is the number the CDSP has retired. At most one step is outstanding, so
    `hostSeq ∈ {cdspSeq, cdspSeq + 1}`. -/
structure DoorbellState where
  phase : DoorbellPhase
  hostSeq : Nat
  cdspSeq : Nat
  lastCmd? : Option StepCmd
  deriving Repr, DecidableEq, Inhabited

namespace DoorbellState

/-- Fresh slot: idle, both sequences zero, no posted command. -/
def init : DoorbellState :=
  { phase := .idle, hostSeq := 0, cdspSeq := 0, lastCmd? := none }

end DoorbellState

/-- Command bounds required of a posted step. -/
def StepCmd.bounded (cfg : DoorbellConfig) (cmd : StepCmd) : Prop :=
  0 < cmd.layerCount ∧
  1 ≤ cmd.batchTokens ∧
  cmd.batchTokens ≤ cfg.maxBatchTokens ∧
  cmd.vaBankIdx < cfg.numVaBanks ∧
  cmd.vaBankOffset < doorbellI32Bound ∧
  cmd.vaBankOffset + cmd.engramByteLen ≤ cfg.bankByteCap ∧
  cmd.engramByteLen ≤ cfg.engramStagingBytes

instance (cfg : DoorbellConfig) (cmd : StepCmd) : Decidable (StepCmd.bounded cfg cmd) := by
  unfold StepCmd.bounded
  infer_instance

/-- Phase agrees with the sequence gap and with whether a command is posted.
    `idle`: nothing outstanding. `inFlight`: exactly one unretired command.
    `draining`: host has asked to stop and will post nothing further; a command may still be
    outstanding. `stopped`: CDSP has acknowledged and the slot is inert. -/
def phaseConsistent (s : DoorbellState) : Prop :=
  match s.phase with
  | .idle => s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none
  | .inFlight => s.hostSeq = s.cdspSeq + 1 ∧ s.lastCmd?.isSome = true
  | .draining =>
      (s.hostSeq = s.cdspSeq ∨ s.hostSeq = s.cdspSeq + 1) ∧
      (s.lastCmd?.isSome = true ↔ s.hostSeq = s.cdspSeq + 1)
  | .stopped => s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none

instance (s : DoorbellState) : Decidable (phaseConsistent s) := by
  unfold phaseConsistent
  cases s.phase <;> infer_instance

/-- Full slot invariant: valid config, at most one step in flight, phase/sequence agreement,
    and (when a command is posted) that command's bounds. -/
def DoorbellInvariant (cfg : DoorbellConfig) (s : DoorbellState) : Prop :=
  cfg.valid ∧
  s.cdspSeq ≤ s.hostSeq ∧
  s.hostSeq ≤ s.cdspSeq + 1 ∧
  phaseConsistent s ∧
  ∀ cmd, s.lastCmd? = some cmd → StepCmd.bounded cfg cmd

instance (cfg : DoorbellConfig) (s : DoorbellState) : Decidable (DoorbellInvariant cfg s) := by
  unfold DoorbellInvariant
  infer_instance

/-- Host may write the slot only while it is idle (no command outstanding, session open). -/
def hostCanWrite (s : DoorbellState) : Prop :=
  s.phase = .idle

/-- CDSP may write the slot only while a command is in flight. -/
def cdspCanWrite (s : DoorbellState) : Prop :=
  s.phase = .inFlight

/-- Post `cmd`. Refused unless the slot is idle and `cmd` is in bounds. -/
def submitStep (cfg : DoorbellConfig) (s : DoorbellState) (cmd : StepCmd) : Option DoorbellState :=
  match s.phase with
  | .idle =>
    if decide (StepCmd.bounded cfg cmd) then
      some {
        phase := .inFlight
        hostSeq := s.hostSeq + 1
        cdspSeq := s.cdspSeq
        lastCmd? := some cmd
      }
    else
      none
  | .inFlight => none
  | .draining => none
  | .stopped => none

/-- Retire the in-flight step. Refused unless the slot is in flight and `done.seq = hostSeq`. -/
def completeStep (s : DoorbellState) (done : StepCompletion) : Option DoorbellState :=
  match s.phase with
  | .inFlight =>
    if done.seq = s.hostSeq then
      some { phase := .idle, hostSeq := s.hostSeq, cdspSeq := s.cdspSeq + 1, lastCmd? := none }
    else
      none
  | .idle => none
  | .draining => none
  | .stopped => none

/-- Host requests shutdown. Legal from `idle` (nothing outstanding → `stopped` immediately) or
    `inFlight` (the outstanding step must still be retired → `draining`). -/
def requestShutdown (s : DoorbellState) : Option DoorbellState :=
  match s.phase with
  | .idle => some { s with phase := .stopped }
  | .inFlight => some { s with phase := .draining }
  | .draining => none
  | .stopped => none

/-- CDSP acknowledges shutdown. From `draining` with a step still outstanding, the acknowledgement
    retires that step. From `stopped` it is a no-op success. -/
def ackShutdown (s : DoorbellState) : Option DoorbellState :=
  match s.phase with
  | .draining =>
      some { phase := .stopped, hostSeq := s.hostSeq, cdspSeq := s.hostSeq, lastCmd? := none }
  | .stopped => some s
  | .idle => none
  | .inFlight => none

/-- Re-open a stopped slot. Refused unless it is stopped and quiescent. -/
def resetIdle (s : DoorbellState) : Option DoorbellState :=
  match s.phase with
  | .stopped =>
    if s.hostSeq = s.cdspSeq ∧ s.lastCmd? = none then
      some { s with phase := .idle }
    else
      none
  | .idle => none
  | .inFlight => none
  | .draining => none

end LeanInfer.Contracts
