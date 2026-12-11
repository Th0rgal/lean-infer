# Spec Card — Wave 5 (part 2): `linfer serve` and 11-run auto-tuning

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w5-serve-and-tune` off `origin/main` at `d9f7c00` (Wave 5 part 1).
- **Files**
  - `LeanInfer/Contracts/TuneReceipts.lean` (11-run campaign, safety gate, `receipts.json`; `0 import Lean`)
  - `LeanInfer/Contracts/PrefixCache.lean` (4 KB aligned disjoint spans, longest-prefix lookup)
  - `LeanInfer/Proofs/TuneReceiptsProofs.lean`, `LeanInfer/Proofs/PrefixCacheProofs.lean`
  - `LeanInfer/Host/PrefixCache.lean`, `LeanInfer/Host/Serve.lean`, `LeanInfer/Host/ServeCli.lean`
  - `LeanInfer/Audit/Serve.lean`, `LeanInfer/Host/HostTestCli.lean`, `lakefile.lean`, `LeanInfer/Lint/TrustedGate.lean`

### Spec Card: `LeanInfer.Contracts.TuneReceipts` and `LeanInfer.Contracts.PrefixCache`

- **Intent & violation harm:** A campaign that is not exactly eleven ordered runs (`runId = 0,1,…`) lets a short or reordered sweep pick a winner. Selecting a run with `adspSsrCount > 0`, `lmkdKillCount > 0`, or `pageCacheDeltaKb > 0` reports a decode rate from a crash or from pages that were not flushed. A prefix span that is not a positive multiple of 4096, or that overlaps another span, is not a legal `O_DIRECT` read and can return another entry's bytes.

- **Requirement mapping:**
  - `R1` (exactly 11 runs, `runId = i` then `i+1`, `mtpWidth ∈ 1..8`, `chunkTokens ∈ {16,32,64}`, `engramPrefetchDepth ∈ 1..4`) → `TuneCampaign.valid`, `TuneCampaign.validBool`, `TuneCampaign.valid_iff_validBool`
  - `R2` (`adspSsrCount = 0`, `lmkdKillCount = 0`, `pageCacheDeltaKb = 0`, RSS and temperature within limits, `effectiveTokPerSec > 0`) → `TuneRunReceipt.passesSafety`
  - `R3` (the winner is the safety-passing run with the highest throughput; ties break on lower `peakTempC`, then lower `runId`; an invalid campaign or a campaign with no safe run returns `none`) → `selectBestReceipt`, `selectBestReceipt_sound`, `selectBestReceipt_none_iff`
  - `R4` (`prefixPageBytes = 4096`, `offsetBytes` and `byteLen` are page multiples, `byteLen > 0`, the span fits, and distinct entries are disjoint) → `PrefixCacheLayout.valid`, `PrefixCacheLayout.valid_iff_validBool`, `prefix_valid_entry_aligned`
  - `R5` (lookup returns the longest stored token prefix with a matching hash, and the lowest index on a length tie) → `lookupPrefix`

- **Verification / runtime boundary:** `selectBestReceipt` sees only the campaign. It does not measure the phone. `lookupPrefix` sees only the layout. The host writes a page with `IO.FS` (the `O_DIRECT` shim is read-only) and reads it back with `odirectPread`. `linfer-serve` binds `127.0.0.1:8090` unless `--host` / `--port` say otherwise. With no weights loaded, `POST /v1/chat/completions` runs the loopback MTP tree (`M = 1..8`) through `verifyMtpDraft` and returns JSON or SSE. A real CDSP completion replaces `decodeTokens` and leaves the HTTP bytes unchanged.

- **Reachable positive trace:** `selectBestReceipt tuneCampaign11 = some (tuneRun 7 8 64 4 48 52)`. `lookupPrefix` on `[1,2]`, `[1,2,3,4]`, `[9]` returns the 8192 B entry at offset 4096 for query `[1,2,3,4,5]`. `GET /health` is 200 and names `qwen4-35b-a3b-linfer`. `POST` with `max_tokens = 4` and width 4 emits `[5,1,7,9]`.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `selectBestReceipt_sound`, `selectBestReceipt_none_iff`, `prefix_valid_entry_aligned`, both `valid_iff_validBool` theorems in the contract files. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted (`decide`):** a 10-run campaign is not valid; an SSR on run 3, an `lmkd` kill on run 7, and `pageCacheDeltaKb = 4` on run 7 are not the winner. Offset `4095`, length `100`, an overlap, and a span past capacity are not valid layouts.
  - **Unchecked (TCB):** the counters a device would write into `receipts.json`, the `O_DIRECT` shim, and `LeanSys.Http`. The on-device `>= 35–40+ tok/s` gate stays open.
  - **Outside scope:** `c/`, `TRUSTED.md`, `lean-native`, `lean-sys`. No new C.

- **Host enforcement:** `linfer-host-test` writes two disjoint prefix pages, reads them back through `O_DIRECT`, looks up the longer prefix, and refuses the overlapping write. The same binary dispatches `/health`, `/v1/models`, a JSON completion, an SSE stream, a 400, a 404, and a 405 in process. `linfer-serve --self-check` exits 0.
