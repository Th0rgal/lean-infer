# Routed expert projections on CDSP

Repository `Th0rgal/lean-infer`, base `3645aee10c3f2f082f576613172a783c4e872041`.
Covers `LeanInfer/Host/{Runtime,OdirectFfi}.lean`,
`LeanInfer/Proofs/DoorbellProofs.lean`, `c/linfer_host_shim.c`,
`tests/expert_dsp.{c,sh}` and the corresponding `TRUSTED.md` entries.

## Opt-in and placement

The default routed expert path remains on the host. For qualification,
`LINFER_CDSP_EXPERTS=1` requires a live CDSP handle at model open. With
`linfer-serve`, supply `--cdsp` or `--cdsp-uri` and obtain a successful
probe. An absent variable or `0` selects the existing host path. Other
values abort model loading. Rebuild the Lean executable and shim together
because the internal FFI takes an additional handle. The Lean argument
defaults to zero for existing callers.

For active experts in windows of up to eight, the host prefetches any
uncached paged pairs in parallel across the worker pool (`par_run_ext`),
stages up to eight active pairs and at most eight total token-expert rows
into `rpcmem`, and dispatches fused Method 2 command `3` (`MoePairDesc`
descriptors at `w_off` followed by gathered F32 input rows at `x_off`,
deduplicating singleton token inputs within a batch). For each descriptor
in the batch, the DSP skeleton runs `gate/up`, applies `SwiGLU` in VTCM
(or `.bss` fallback), quantizes activations with the selected Hadamard
transform, and runs the `down` projection into `y_off` within a single
FastRPC round-trip. The host retains softmax selection, routing weights
and combination with the shared branch. That branch's projections follow
the [ordinary projection policy](CDSP_TRANSPORT.md).
`LINFER_CDSP_BATCH` controls that separate policy. Expert batching is
intrinsic to the new opt-in.

Both hidden and intermediate widths must be positive multiples of 64
and at most 4096. One packed gate/up and down pair must fit 4 MiB.
Unsupported pairs, allocation failures, short reads and unacknowledged
commands fail the call. The operation returns its Lean result only after
every expert completes. Staging and execution errors latch until CDSP
session teardown, so subsequent requests cannot silently use CPU results.
A rejected precondition before dispatch leaves the session unchanged.

## Memory and ownership

One mutex serializes the process's expert staging session. A second handle
is rejected while the first owns it. Callers must finish inference and
close all banks before closing the session. Serialize close with new bank
opens. The glibc bridge refuses close with a caller-owned mapping still
live and retains the expert counters and any latched failure. Allocation is lazy.

- Same-bank resident `rpcmem` weights are used at their original offsets.
  Other weights use a shared staging allocation with 12 MiB of payload
  (holding up to eight `HQ3_HAD`/`HQ2_HAD` pairs or three `HQ8` pairs per
  command), a 4096-byte control page and two 256 KiB vector windows. A pair
  is staged once per active expert, then reused for every group of rows.
- A paged pair uses the existing [expert cache](EXPERT_CACHE.md) when
  eligible. A slot stays exclusive through its batch retirement.
  Failed fills or dispatches invalidate open slots. Uncached paged reads use a
  reusable 4 MiB aligned private destination for slot 0 and temporary aligned
  worker buffers for concurrent overflow reads. Unaligned reads may additionally
  use the existing bounded bounce buffer. No direct file read targets rpcmem.

The persistent session allocations (`12 MiB + BR_EXTRA` staging plus optional
4 MiB uncached `io` buffer) cost at most 17,305,600 bytes per active session,
before allocator overhead. They are separate from bank and cache budgets.
The runtime releases them when that CDSP handle closes. These allocations
and the transport's 32-slot limit require independent headroom checks
before hardware qualification.

## Counters and evidence

Session teardown writes `[cdsp-experts]` to standard error. Each
`gu_submitted` or `dn_submitted` counts an attempted projection.
`gu_completed` and `dn_completed` require transport success, a matching
completion sequence and zero DSP status. `pairs` counts completed active
experts. `token_hits` counts completed token/expert assignments, including
completed groups before an error. `staged_bytes` counts weight copies into
rpcmem, including copies from cache hits. `error` records a latched status.
These counters cover routed projections only.

- **Kernel-checked.** `rpc_expert_pair_windows` proves that batches of one
  through eight fit the input limits for both projections and that the
  output strip covers both 2E and H rows within the stated width limits.
  `rpc_batch_windows` bounds the strip by the available output window.
- **Executable.** Run `bash tests/expert_dsp.sh` and
  `bash tests/expert_dsp.sh --sanitize` on Linux with the Lean shared
  runtime and a direct-read filesystem. The exported operation receives
  real Lean arrays. A mock FastRPC provider invokes the scalar skeleton.
  HQ3 routes ten tokens in groups of nine and one, producing two fused
  `cmd == 3` commands (`8` rows then `1 + 1` rows). Resident RAM, resident rpcmem,
  paged, cold-cache and warm-cache results must agree with the host within
  `1e-5 × (1 + |reference|)` per element. A warm replay must issue zero
  file reads. The fixture also checks a 2048 × 512 HQ2 singleton with two
  selected experts, parallel worker prefetch and one fused `cmd == 3` command.
  A missing completion, failed allocation and truncated input must fail.
  Run `bash tests/bridge.sh` separately to check the helper transport.
- **Trusted and outside scope.** The proof does not cover C indexing,
  synchronization, driver coherence, timing, recovery from a hung RPC,
  numeric parity on HVX, or the physical execution unit. Synthetic tests
  establish neither model quality nor speed. Keep this option disabled
  in production until physical qualification succeeds.
