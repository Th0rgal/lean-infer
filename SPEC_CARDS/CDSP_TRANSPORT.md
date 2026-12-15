# CDSP bank transport

## Observable contract

A loaded RPC bank has one live allocation until all acquired operations drain. The host serializes commands. A submitted strip succeeds only when FastRPC returns success, the completion sequence matches the submitted sequence and the DSP status is zero. A failed command produces an IO error. Closing an active helper session with mapped banks is rejected.

The first 64 bytes of the control page contain `DoorbellState`. Weights begin at byte 4096. Input and output scratch each hold up to 65,536 floats beyond the aligned weight extent. Offsets in the command are relative to the weight base. The `BR_LIMIT` allocation cap (`1920 MiB + BR_EXTRA`) covers a full `1920 MiB` VA bank plus control and scratch, matching `DoorbellConfig.valid` (`bankByteCap <= 1920 MiB`). If `rpcmem` allocation returns `NULL` (on native FastRPC or via the Bionic helper when DSP 32-bit VA space is full), `linfer_bank_open` falls back to 4096-byte aligned host RAM. A preposted command returns after one completion. An initially idle slot keeps the polling protocol.

## Scope and evidence

[Doorbell](../LeanInfer/Contracts/Doorbell.lean) describes the pure command lifecycle. The kernel does not prove the C wire format, FastRPC ABI, OS descriptor ownership, DMA coherence or progress. The glibc transport requires the glibc 2.34 spawn close-from action and supports the probe and bank path. Standalone Method 1 byte-array calls require native FastRPC.

Run `bash tests/bridge.sh` on glibc Linux. The test substitutes a memfd provider and a test launcher. It checks the probe, invalid allocation, two shared-weight updates, an invalid format, busy close and reopening. The Android linker, vendor driver, HVX timing and cache behavior require physical-device receipts.

The host samples available RAM and cgroup headroom before preloading each bank, including pinned banks. It pages a bank when the expected remainder would fall below 2560 MiB plus 8 MiB for staging. Concurrent allocations can still reduce available memory. Monitor the device throughout a run.

## Tuning receipts

For a 512-token prefill, pass `--tune-out receipts.json --tune-prompt TEXT_PATH` with a tokenizer, model and Engram. The CLI takes the first 512 encoded tokens. Capture standard error for per-run prompt and decode counts, elapsed milliseconds and MTP acceptances. The first generated token belongs to prefill. The integer throughput gate rounds down. Use raw counts and durations for fractional rates.

A trusted device monitor must expose three readable decimal files. Set `LINFER_ADSP_SSR_COUNT` and `LINFER_LMKD_KILL_COUNT` to cumulative event counter paths and `LINFER_PEAK_TEMP_MC` to a running peak in millidegrees Celsius. Verify collector coverage and freshness separately. Missing or malformed samples and counter resets abort tuning. The host samples the counters before and after each run, uses process-lifetime VmHWM and records positive net growth of system-wide Cached in KiB. Concurrent activity can affect this reading. A zero delta alone cannot establish that no transient caching occurred.

Host tests inject an unsafe first run and stable subsequent totals. These synthetic samples exercise selection only.

## Batched host projection

For off-device qualification, `LINFER_CDSP_BATCH=1` permits resident rpcmem
projections of at least 4,194,304 quantized weights to use Method 2 for
all supported token counts. Other settings retain the existing threshold
of at most two tokens with one token per command. Floating-point tensors,
paged banks and routed MoE still use their own paths. For the separate
`LINFER_CDSP_EXPERTS=1` option, see [routed experts](CDSP_EXPERTS.md).
The resident projection option requires no change to the ABI,
allocation size, DSP skeleton or FastRPC synchronization.

The input limit is the smaller of eight and 65,536 divided by padded columns,
rounded down. For each resulting batch the row strip is 65,536 divided by
the actual token count, rounded down to a multiple of 64. Width one uses
command 1. Wider batches use command 2 with accumulation disabled.
`rpc_batch_windows` proves that both windows fit and at least one tile
row fits. In C, the caller checks tensor spans and the strip checks both
vector lengths before copying. The host writes zero padding directly in
the shared input window and crops each output into its final destination
only after successful completion. Any strip failure discards the result.

The bridge fixture exercises the same dispatcher below the runtime size
threshold, including a nonzero offset, padded columns, cropped rows and
a single-token tail. It expects 17 versus 5 commands on a 17 × 8195 × 63
case and 64 commands for 512 tokens on 64 × 63 weights. It checks every
output against known HQ4 levels. The mock provider uses the scalar skeleton.
Counts describe dispatches only. Physical execution, VTCM acquisition,
watchdog behavior and speed remain unverified. Keep the opt-in disabled
in production until the staged device gate passes.
