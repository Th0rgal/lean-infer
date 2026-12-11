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

- **Verification / runtime boundary:** `selectBestReceipt` sees only the campaign. It does not measure the phone. `lookupPrefix` sees only the layout. Host writes use in-place positional I/O: `PrefixCacheStore.create` writes zeroed 4 KB pages (it does not `Array.replicate` the whole capacity), and `writeEntry` opens `IO.FS.Handle` with `.readWrite` (no `O_TRUNC`), checks the file size against `capacityBytes`, seeks to `e.offsetBytes` by a bounded read, and writes only the entry bytes. `LeanSys.Posix` exposes `pread` / `writeAll` but not `pwrite`, `lseek`, or `ftruncate`. Reads go through the read-only `O_DIRECT` shim (`odirectPread`). `linfer-serve` binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. `--port`, `--mtp-width`, `--prefix-entries`, and `--max-requests` parse with `String.toNat?`; a missing value, a non-numeric value, `port > 65535`, or `mtp-width` outside `1..8` prints to stderr and exits 1. With no weights loaded, `POST /v1/chat/completions` runs the loopback MTP tree (`M = 1..8`) through `verifyMtpDraft`. `decodeTokens` seeds `[loopbackNext []]` and slices to `count`, so it matches `loopbackTokens [] count`. A real CDSP completion replaces `decodeTokens` and leaves the HTTP bytes unchanged.

- **Reachable positive trace:** `selectBestReceipt tuneCampaign11 = some (tuneRun 7 8 64 4 48 52)`. `lookupPrefix` on `[1,2]`, `[1,2,3,4]`, `[9]` returns the 8192 B entry at offset 4096 for query `[1,2,3,4,5]`, and the 4096 B entry at offset 0 for query `[1,2,9]`. `GET /health` is 200 and names `qwen4-35b-a3b-linfer`. `POST` with `max_tokens = 4` and width 4 emits `[1,5,1,7]` (`loopbackTokens [] 4`). `decodeTokens w n = loopbackTokens [] n` for `w ∈ {1,2,4,8}` and `n ∈ {0,1,2,5,9}`.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `selectBestReceipt_sound` (`¬ tuneBetter r' r` for every other safe run), `selectBestReceipt_none_iff`, `lookupPrefix_sound`, `prefix_valid_entry_aligned` (including `pageMultiple capacityBytes`), both `valid_iff_validBool` theorems in the contract files. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted (`decide`):** a 10-run campaign is not valid; an SSR on run 3, an `lmkd` kill on run 7, and `pageCacheDeltaKb = 4` on run 7 are not the winner. Offset `4095`, length `100`, an overlap, and a span past capacity are not valid layouts. `prefix_trace_shorter_fallback` hits `[1, 2]` on query `[1, 2, 9]`.
  - **Unchecked (TCB):** the counters a device would write into `receipts.json`, the `O_DIRECT` shim, `IO.FS.Handle` positional writes, and `LeanSys.Http`. The on-device `>= 35–40+ tok/s` gate stays open.
  - **Outside scope:** `c/`, `TRUSTED.md`, `lean-native`, `lean-sys`. No new C.

- **Host enforcement:** `linfer-host-test` writes two disjoint prefix pages in place, reads them back through `O_DIRECT`, looks up the longer prefix, falls back to `[1, 2]` for `[1, 2, 9]`, and refuses the overlapping write. The same binary dispatches `/health`, `/v1/models`, a JSON completion, an SSE stream, a 400, a 404, and a 405 in process, checks `decodeTokens` against `loopbackTokens`, accepts a whitespace-padded JSON body, renders `TuneCampaign.toJson` for the 11-run campaign, selects run 7, and rejects the 10-run campaign. `linfer-serve --self-check` exits 0. `linfer-serve --port abc` exits 1 without panicking.
