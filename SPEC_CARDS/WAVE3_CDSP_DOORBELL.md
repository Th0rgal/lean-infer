# Spec Card — Wave 3 (part 4): Persistent CDSP `rpcmem` Doorbell

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w3-cdsp-doorbell` (review `e492bc62`).
- **Files**
  - `LeanInfer/Contracts/Doorbell.lean` (pure protocol; `0 import Lean`)
  - `LeanInfer/Proofs/DoorbellProofs.lean` (kernel proofs and mutant refutations)
  - `LeanInfer/Host/CdspDoorbell.lean` (`DoorbellTransport`, `DoorbellSession`, `mkLoopbackTransport`)
  - `LeanInfer/Host/HostTestCli.lean` (overlapped-prefetch and rejection self-tests)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferHost.lean` (import wiring)

### Spec Card: `LeanInfer.Contracts.Doorbell` (`feat/w3-cdsp-doorbell`, `LeanInfer/Contracts/Doorbell.lean`, `LeanInfer/Proofs/DoorbellProofs.lean`)

- **Intent & violation harm:** The host and the CDSP share one `rpcmem` command slot, and at most one of them may write it. A broken invariant lets a second step overwrite a command the CDSP is still reading, lets a completion retire a step that was never posted, or lets shutdown drop an unretired step and its token count.

- **Requirement mapping:**
  - `R1` (valid config: `numLayers > 0`, `bankByteCap > 0`, `bankByteCap ≤ 1920 MiB` and `< 2^31`, staging 4096-byte aligned, `engramStagingBytes > 0`, `engramStagingBase + engramStagingBytes < 2^31`, `1 ≤ maxBatchTokens ≤ 8`) → `DoorbellConfig.valid`
  - `R2` (at most one step outstanding) → `DoorbellInvariant` (`cdspSeq ≤ hostSeq ≤ cdspSeq + 1`, `phaseConsistent`)
  - `R3` (posted command in bounds) → `StepCmd.bounded`: layer range inside `numLayers`, VA-bank span `vaBankOffset + vaBankByteLen ≤ bankByteCap` (independent of `engramByteLen`), Engram length inside the staging window
  - `R4` (a completion may retire `.inFlight` to `.idle`, or `.draining` with `hostSeq = cdspSeq + 1` while staying `.draining`; `tokensEmitted ≤ batchTokens`, and a non-zero `status` emits no tokens) → `completeStep`
  - `R5` (`ackShutdown` from `.draining` only when `hostSeq = cdspSeq` and no command is posted) → `ackShutdown`
  - `R6` (transitions preserve R1–R5) → `init_invariant`, `submitStep_preserves_invariant`, `completeStep_preserves_invariant`, `requestShutdown_preserves_invariant`, `ackShutdown_preserves_invariant`, `resetIdle_preserves_invariant`
  - `R7` (single writer: host only in `.idle`; CDSP in `.inFlight` or in `.draining` with one unretired step) → `hostCanWrite`, `cdspCanWrite`, `mutual_exclusion_write`
  - `R8` (gap and alignment, derived) → `inflight_bounded`, `engram_staging_aligned`

- **Reachable positive trace:** `submitStep doorbellCfgOk DoorbellState.init doorbellCmdOk` yields `inFlight` at `(hostSeq, cdspSeq) = (1, 0)` (`submit_ok_trace`); completing it with `seq = 1` returns `idle` at `(1, 1)` (`matchedSeq_accepted`). The same completion on a `.draining` slot retires the step and then `ackShutdown` reaches `.stopped` (`complete_while_draining_then_ack`).

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** the six preservation theorems, `mutual_exclusion_write`, `inflight_bounded`, `engram_staging_aligned`. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** double-submit while `inFlight` (`doubleSubmit_rejected`); `batchTokens = 0` and `batchTokens = 9`; `vaBankOffset = 2^31`; `vaBankOffset + vaBankByteLen` past `bankByteCap` (`vaBankSpan_over_cap_rejected`); `layerStart + layerCount` past `numLayers` (`layerRange_over_numLayers_rejected`); a config with `engramStagingBase = 100` fails `valid` and therefore `DoorbellInvariant`; a completion with `seq = cdspSeq` instead of `hostSeq` (`mismatchedSeq_rejected`); `tokensEmitted > batchTokens` (`tokensEmitted_over_batch_rejected`); `ackShutdown` while `.draining` still holds the step (`ackShutdown_refused_while_step_open`).
  - **Unchecked (TCB):** `DoorbellTransport`. `mkLoopbackTransport` is an in-memory fake; the FastRPC `rpcmem` mapping is not in this change. `EngramShard.prefetchAsync` and the `O_DIRECT` shim (`c/linfer_host_shim.c`, unchanged) stay behind their own TCB. `DoorbellSession` is single-owner and non-reentrant; that usage rule is not a kernel proof.
  - **Outside scope:** VTCM ping-pong, HVX/HMX execution, on-device `lmkd` / `adsp_ssr` gates, and any new C. `c/` and `TRUSTED.md` are not modified; no new `@[extern]`.

- **Host enforcement:** `DoorbellSession.submitStep`, `awaitStep`, and `close` commit a new `DoorbellState` only when the matching pure transition returns `some`. `awaitStep` accepts `.inFlight` or a draining slot with one unretired step, commits `completeStep` before reporting a non-zero `status`, and then throws `CDSP step failed`. `runStepWithEngramPrefetch` starts `EngramShard.prefetchAsync` before the step is posted; if that task fails after a successful submit, it reaps the in-flight step with `awaitStep` before rethrowing. `close` drains an in-flight step through `.draining` and calls `transport.shutdown` before `ackShutdown`; from `.idle` it calls `transport.shutdown` before committing `.stopped`, so a thrown shutdown stays retryable. `mkLoopbackTransport.shutdown` clears the posted command and `complete` refuses once stopped. `linfer-host-test` covers the overlap, the double-submit, a zero-token batch, a submit after `close`, a prefetch failure reaped back to `.idle`, a non-zero DSP status, `close` while `.inFlight`, and a shutdown that throws once.
