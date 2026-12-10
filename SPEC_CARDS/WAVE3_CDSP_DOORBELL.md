# Spec Card — Wave 3 (part 4): Persistent CDSP `rpcmem` Doorbell

- **Repo / pin:** `Th0rgal/lean-infer` @ `9ff46ef` (`origin/main`), branch `feat/w3-cdsp-doorbell`.
- **Files**
  - `LeanInfer/Contracts/Doorbell.lean` (pure protocol; `0 import Lean`)
  - `LeanInfer/Proofs/DoorbellProofs.lean` (kernel proofs and mutant refutations)
  - `LeanInfer/Host/CdspDoorbell.lean` (`DoorbellTransport`, `DoorbellSession`, `mkLoopbackTransport`)
  - `LeanInfer/Host/HostTestCli.lean` (overlapped-prefetch and rejection self-tests)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferHost.lean` (import wiring)

### Spec Card: `LeanInfer.Contracts.Doorbell` (`Th0rgal/lean-infer@9ff46ef`, `LeanInfer/Contracts/Doorbell.lean`, `LeanInfer/Proofs/DoorbellProofs.lean`)

- **Intent & violation harm:** The host and the CDSP share one `rpcmem` command slot, and at most one of them may write it. A broken invariant lets a second step overwrite a command the CDSP is still reading, or lets a completion retire a step that was never posted.

- **Requirement mapping:**
  - `R1` (valid config: `bankByteCap ≤ 1920 MiB` and `< 2^31`, staging 4096-byte aligned, `1 ≤ maxBatchTokens ≤ 8`) → `DoorbellConfig.valid`
  - `R2` (at most one step outstanding) → `DoorbellInvariant` (`cdspSeq ≤ hostSeq ≤ cdspSeq + 1`, `phaseConsistent`)
  - `R3` (posted command in bounds) → `StepCmd.bounded` inside `DoorbellInvariant`
  - `R4` (transitions preserve R1–R3) → `init_invariant`, `submitStep_preserves_invariant`, `completeStep_preserves_invariant`, `requestShutdown_preserves_invariant`, `ackShutdown_preserves_invariant`, `resetIdle_preserves_invariant`
  - `R5` (single writer) → `mutual_exclusion_write`
  - `R6` (gap and alignment, derived) → `inflight_bounded`, `engram_staging_aligned`

- **Reachable positive trace:** `submitStep doorbellCfgOk DoorbellState.init doorbellCmdOk` yields `inFlight` at `(hostSeq, cdspSeq) = (1, 0)` (`submit_ok_trace`); completing it with `seq = 1` returns `idle` at `(1, 1)` (`matchedSeq_accepted`).

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** the six preservation theorems, `mutual_exclusion_write`, `inflight_bounded`, `engram_staging_aligned`. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** double-submit while `inFlight` (`doubleSubmit_rejected`); `batchTokens = 0` and `batchTokens = 9`; `vaBankOffset = 2^31`; a config with `engramStagingBase = 100` fails `valid` and therefore `DoorbellInvariant`; a completion with `seq = cdspSeq` instead of `hostSeq` (`mismatchedSeq_rejected`).
  - **Unchecked (TCB):** `DoorbellTransport`. `mkLoopbackTransport` is an in-memory fake; the FastRPC `rpcmem` mapping is not in this change. `EngramShard.prefetchAsync` and the `O_DIRECT` shim (`c/linfer_host_shim.c`, unchanged) stay behind their own TCB.
  - **Outside scope:** VTCM ping-pong, HVX/HMX execution, on-device `lmkd` / `adsp_ssr` gates, and any new C. `c/` and `TRUSTED.md` are not modified; no new `@[extern]`.

- **Host enforcement:** `DoorbellSession.submitStep`, `awaitStep`, and `close` commit a new `DoorbellState` only when the matching pure transition returns `some`. `runStepWithEngramPrefetch` starts `EngramShard.prefetchAsync` before the step is posted and waits for those reads before collecting the reply. `linfer-host-test` covers the overlap, the double-submit, a zero-token batch, and a submit after `close`.
