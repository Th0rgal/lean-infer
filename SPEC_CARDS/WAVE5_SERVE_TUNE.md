# Spec Card — Wave 5 (part 2): `linfer serve` and 11-run auto-tuning

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w5-serve-and-tune` off `origin/main` at `d9f7c00` (Wave 5 part 1). Review `f1368099` fixes are on this branch after `f2377b7`.
- **Files**
  - `LeanInfer/Contracts/TuneReceipts.lean` (11-run campaign, safety gate, `receipts.json`; `0 import Lean`)
  - `LeanInfer/Contracts/PrefixCache.lean` (4 KB aligned disjoint spans, longest-prefix lookup)
  - `LeanInfer/Proofs/TuneReceiptsProofs.lean`, `LeanInfer/Proofs/PrefixCacheProofs.lean`
  - `LeanInfer/Host/PrefixCache.lean`, `LeanInfer/Host/Serve.lean`, `LeanInfer/Host/ServeCli.lean`
  - `LeanInfer/Audit/Serve.lean`, `LeanInfer/Host/HostTestCli.lean`, `lakefile.lean`, `LeanInfer/Lint/TrustedGate.lean`

### Spec Card: `LeanInfer.Contracts.TuneReceipts` and `LeanInfer.Contracts.PrefixCache`

- **Intent & violation harm:** A campaign that is not exactly eleven ordered runs (`runId = 0,1,…`) lets a short or reordered sweep pick a winner. Selecting a run with `adspSsrCount > 0`, `lmkdKillCount > 0`, or `pageCacheDeltaKb > 0` reports a decode rate from a crash or from pages that were not flushed. A prefix span that is not a positive multiple of 4096, or that overlaps another span, is not a legal `O_DIRECT` read and can return another entry's bytes. Requiring the stored prefix hash to equal a hash of the whole query drops a shorter stored prefix of a longer query.

- **Requirement mapping:**
  - `R1` (exactly 11 runs, `runId = i` then `i+1`, `mtpWidth ∈ 1..8`, `chunkTokens ∈ {16,32,64}`, `engramPrefetchDepth ∈ 1..4`) → `TuneCampaign.valid`, `TuneCampaign.validBool`, `TuneCampaign.valid_iff_validBool`
  - `R2` (`adspSsrCount = 0`, `lmkdKillCount = 0`, `pageCacheDeltaKb = 0`, RSS and temperature within limits, `effectiveTokPerSec > 0`) → `TuneRunReceipt.passesSafety`
  - `R3` (the winner is the safety-passing run that no other safe run beats under `tuneBetter`: higher throughput, then lower `peakTempC`, then lower `runId`; an invalid campaign or a campaign with no safe run returns `none`) → `selectBestReceipt`, `selectBestReceipt_sound`, `selectBestReceipt_none_iff`
  - `R4` (`prefixPageBytes = 4096`, `capacityBytes` is a positive multiple of 4096, `offsetBytes` and `byteLen` are page multiples, `byteLen > 0`, the span fits, and distinct entries are disjoint) → `PrefixCacheLayout.valid`, `PrefixCacheLayout.valid_iff_validBool`, `prefix_valid_entry_aligned`
  - `R5` (lookup returns the longest stored token prefix of the query via `isTokenPrefixBool`, and the lowest index on a length tie; `prefixHash` is stored metadata and is not consulted, so `[1, 2]` still matches `[1, 2, 9]`) → `lookupPrefix`, `lookupPrefix_sound`

- **Verification / runtime boundary:** `selectBestReceipt` sees only the campaign. It does not measure the phone. `lookupPrefix` sees only the layout. Host create and write are true `O_DIRECT` in-place `pwrite`s, locked in `TRUSTED.md`: `odirectOpenRw` opens `O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC` (mode `0600`), and `odirectPwrite` copies `data` into a 4096-aligned bounce buffer and writes it with `pwrite` (no `FILE*`, so no `fread`/`fwrite` without an intervening `fseek`). `PrefixCacheStore.create` writes zeroed 4 KB pages at `i * 4096` (O(4 KB) RAM, no `Array.replicate` of the whole capacity, 0 page-cache growth). `writeEntry` checks `accepts` and `odirectSize st.fd == capacityBytes`, then `odirectPwrite st.fd e.offsetBytes data` (O(`data.size`) RAM and I/O). Reads stay on the same descriptor via `odirectPread`. `linfer-serve` binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. `--port`, `--mtp-width`, `--prefix-entries`, and `--max-requests` parse with `String.toNat?`; a missing value, a non-numeric value, `port > 65535`, or `mtp-width` outside `1..8` prints to stderr and exits 1. With no weights loaded, `POST /v1/chat/completions` runs the loopback MTP tree (`M = 1..8`) through `verifyMtpDraft`. `decodeTokens` seeds `[loopbackNext []]` and slices to `count`, so it matches `loopbackTokens [] count`. A real CDSP completion replaces `decodeTokens` and leaves the HTTP bytes unchanged.

- **Reachable positive trace:** `selectBestReceipt tuneCampaign11 = some (tuneRun 7 8 64 4 48 52)`. `lookupPrefix` on `[1,2]`, `[1,2,3,4]`, `[9]` returns the 8192 B entry at offset 4096 for query `[1,2,3,4,5]`, and the 4096 B entry at offset 0 for query `[1,2,9]`. `GET /health` is 200 and names `qwen4-35b-a3b-linfer`. `POST` with `max_tokens = 4` and width 4 emits `[1,5,1,7]` (`loopbackTokens [] 4`). `decodeTokens w n = loopbackTokens [] n` for `w ∈ {1,2,4,8}` and `n ∈ {0,1,2,5,9}`.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `selectBestReceipt_sound` (`¬ tuneBetter r' r` for every other safe run), `selectBestReceipt_none_iff`, `lookupPrefix_sound`, `prefix_valid_entry_aligned` (including `pageMultiple capacityBytes`), both `valid_iff_validBool` theorems in the contract files. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted (`decide`):** a 10-run campaign is not valid; an SSR on run 3, an `lmkd` kill on run 7, and `pageCacheDeltaKb = 4` on run 7 are not the winner. Offset `4095`, length `100`, an overlap, and a span past capacity are not valid layouts. `prefix_trace_shorter_fallback` hits `[1, 2]` on query `[1, 2, 9]`.
  - **Unchecked (TCB):** the counters a device would write into `receipts.json`, the `O_DIRECT` shim (`odirectOpenRw`, `odirectPwrite`, `odirectPread`), and `LeanSys.Http`. The on-device `>= 35–40+ tok/s` gate stays open.
  - **Outside scope:** `lean-native`, `lean-sys`. `c/linfer_host_shim.c` and `LeanInfer/Host/OdirectFfi.lean` are line- and FNV-locked in `TRUSTED.md`.

- **Host enforcement:** `linfer-host-test` writes two disjoint prefix pages in place with `odirectPwrite`, reads them back through `O_DIRECT`, looks up the longer prefix, falls back to `[1, 2]` for `[1, 2, 9]`, refuses the overlapping write, and rejects `odirectPwrite` at offset `4095` and length `100`. The same binary dispatches `/health`, `/v1/models`, a JSON completion, an SSE stream, a 400, a 404, and a 405 in process, checks `decodeTokens` against `loopbackTokens`, accepts a whitespace-padded JSON body, renders `TuneCampaign.toJson` for the 11-run campaign, selects run 7, and rejects the 10-run campaign. `linfer-serve --self-check` exits 0. `linfer-serve --port abc` exits 1 without panicking.

### Decode rate shown by Orb

This update covers `LeanInfer/Host/Runtime.lean`, `Serve.lean` and `HostTestCli.lean` in `Th0rgal/lean-infer` from base `e4d49f6913faab2db2127d81925451876e8cdb16`.

`Qwen4Runtime.decodeRateTenths` excludes the first output because prefill supplies its logits. The live badge and the chat response truncate the rate to tenths of a token per second. The tuner truncates to whole tokens per second. Usage and cumulative generated counts include every emitted token. A new prefill resets the displayed rate. Zero elapsed milliseconds or fewer than two outputs yield zero decode throughput.

The host suite checks four outputs over 800 ms. Three decoded tokens give 3.75 tok/s, displayed as 3.7 with four completion tokens. A one-output generation advances the live count by one with zero decode speed. These are executable checks. The selection proofs cover receipt ordering and safety predicates. Timing accuracy and Android badge rendering still require device verification.

### Draft evidence for off-device comparisons

This update covers `LeanInfer/Host/Runtime.lean`, `Serve.lean`, `HostTestCli.lean`,
`scripts/bench.py` and `tests/bench_http.py` from base `5b1905e8fd7dea3cd0ea0cf095eee85275a53b67`.
For each generation, `RuntimeGenStats.mtpDrafted` counts completed `mtpDraftOne`
calls. The non-streaming response exposes this as `linfer_telemetry.mtp_drafted`.
Width 1, absent MTP, or a request satisfied by prefill alone produces zero.
With width 4 and four remaining outputs, the first step drafts three times
even if verification rejects every draft. Neither the anchor nor cache warmup
contributes. Each accepted draft counts toward `mtpAccepted` before truncation.

The host test compares width 1 and width 4 on the same small model. The HTTP
fixtures distinguish zero attempts from zero acceptance and reject missing
evidence during speculative comparisons. These are executable checks. They do
not prove rollback correctness, hardware placement or latency. The 11-run
tuner receipt and selection contracts are unchanged.
