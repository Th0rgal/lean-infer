# Spec Card — Wave 4 (part 2): VTCM block-4 top-512 causal QSA FlashAttention

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w4-qsa-flash` off `origin/main` at `c49888d` (PR #9).
- **Files**
  - `LeanInfer/Contracts/QsaFlash.lean` (VTCM layout + causal step plan; `0 import Lean`)
  - `LeanInfer/Proofs/QsaFlashProofs.lean` (kernel proofs, Qwen4 sequential / `M = 4` traces, mutant refutations)
  - `LeanInfer/Cpu/QsaFlashRef.lean` (dense vs block-4 online-softmax CPU reference)
  - `LeanInfer/Hexagon/Lower.lean` (`lowerQsaFlashModule`, closed ABI)
  - `LeanInfer/Hexagon/EmitCli.lean` (`linfer-hexagon-emit qsa` freestanding gate)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferCpu.lean`, `LeanInfer/Cpu/CpuTestCli.lean`, `LeanInfer/Proofs/HexagonFreestandingProofs.lean`

### Spec Card: `LeanInfer.Contracts.QsaFlash` (`feat/w4-qsa-flash`, `LeanInfer/Contracts/QsaFlash.lean`, `LeanInfer/Proofs/QsaFlashProofs.lean`, `LeanInfer/Hexagon/Lower.lean`)

- **Intent & violation harm:** One QSA layer keeps packed Q and its sigmoid gate, the new K/V tokens, an FP32 online-softmax scratch, and the BF16 attention output inside 8 MB of VTCM. A broken layout lets the flash kernel overwrite another region. A non-causal MTP mask, or a block that starts past the cache, lets a query read a key that has not been written yet.

- **Requirement mapping:**
  - `R1` (8 MB VTCM, four regions pairwise disjoint, 128 B aligned, non-empty, `endOff ≤ vtcmTotalBytes`) → `QsaVtcmConfig.valid`, `qsa_vtcm_regions_disjoint`
  - `R2` (all four floors: `qsaQAndGateMinBytes` = `maxBatchTokens * numQHeads * headDim * 2 * 2`, `qsaKvNewMinBytes` = `maxBatchTokens * numKvHeads * headDim * 2 * 2`, `qsaScratchMinBytes` = `maxBatchTokens * blockSize * maxActiveBlocks * 4 + maxBatchTokens * (headDim + 2) * 4 + blockSize * numKvHeads * headDim * 2 * 2` (FP32 scores + FP32 online-softmax accumulators and `(m, l)` + one BF16 block-4 KV tile), `qsaAttnOutMinBytes` = `maxBatchTokens * numQHeads * headDim * 2`, and `blockSize * maxActiveBlocks ≤ 512`) → `QsaVtcmConfig.valid`, `qsa_buffers_meet_floors`
  - `R3` (`0 < numLayers`, `0 < numKvHeads ≤ numQHeads`, `numQHeads % numKvHeads = 0`, `0 < ropeDim ≤ headDim`, `ropeDim % 2 = 0`, `blockSize = 4`, `0 < maxActiveBlocks`, `1 ≤ maxBatchTokens ≤ 64`, `0 < maxKvSeqLen`, `maxKvSeqLen % blockSize = 0` so a block-4 padded read never overruns `ddr_kv_cache`) → `QsaVtcmConfig.valid`
  - `R4` (a step is accepted only when `layerIdx < numLayers`, `1 ≤ batchTokens ≤ maxBatchTokens`, `kvSeqLen + batchTokens ≤ maxKvSeqLen`, `1 ≤ activeBlocks.length ≤ maxActiveBlocks`, the active blocks are pairwise distinct and each starts before `kvSeqLen + batchTokens`, and `treeMask` is a causal `batchTokens × batchTokens` matrix) → `planQsaStep`, `qsa_plan_causal_and_bounded`
  - `R5` (`linfer_cdsp_qsa_block4_flash` calls `linfer_hvx_qsa_block4_flash` (`cdspLeafExterns[6]`) with 128 B byte GEPs of `vtcm_q_and_gate`, `vtcm_kv_new`, `vtcm_scratch`, `vtcm_attn_out` from `vtcm_base`, plus `ddr_kv_cache`, `cos_sin_qk_norm`, `active_blocks`, and `tree_mask`) → `qsaFlashFn`, `lowerQsaFlashModule`
  - `R6` (lowering refuses an invalid `cfg`, `batchTokens` outside `1..maxBatchTokens`, `kvSeqLen + batchTokens` past `maxKvSeqLen`, `activeBlockCount = 0`, `activeBlockCount` past `maxActiveBlocks`, or a length above `2^31 - 1`. It does not take `layerIdx`, `active_blocks`, or `tree_mask`) → `lowerQsaFlashModule`, `lowerQsaFlashModule_sound`

- **Verification / runtime boundary:** `lowerQsaFlashModule target cfg batchTokens kvSeqLen activeBlockCount` does not see `layerIdx`, `active_blocks`, or `tree_mask`. The host MUST validate `planQsaStep cfg layerIdx batchTokens kvSeqLen activeBlocks treeMask` (which enforces `qsa_plan_causal_and_bounded`, including `kvSeqLen + batchTokens ≤ maxKvSeqLen` and `1 ≤ activeBlockCount`) before it populates `active_blocks` and `tree_mask`. The kernel then only reads those selected block-4 spans. Caller / C-leaf TCB: `vtcm_base` is 128 B aligned; `active_blocks` entries are in range and pairwise distinct; `tree_mask` is a valid causal matrix.

- **Reachable positive trace:** `planQsaStep qwen4QsaCfg 0 4 8 qsaActive2 qsaSeqMask4` returns a sequential 4-token tile on layer 0 (`qwen4_qsa_seq_trace`). `planQsaStep qwen4QsaCfg 9 4 16 qsaActive2 qsaMtpMask4` returns the `M = 4` tree on layer 9 (`qwen4_qsa_mtp4_trace`). `lowerQsaFlashModule qwen4QsaCfg 64 512 128` returns `some` (`qwen4QsaLower_nonvacuous`). Floors at `maxBatchTokens = 64`: Q+gate `1048576`, new K/V `131072`, scratch `131072 + 66048 + 8192 = 205312` (`≤ 2 MiB`), attention output `524288`. Layout uses `3.75 MB ≤ 8 MB`.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `qsa_vtcm_regions_disjoint`, `qsa_buffers_meet_floors`, `qsa_plan_causal_and_bounded`, `lowerQsaFlashModule_sound`. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** `kv_new` overlapping `q_and_gate`; undersized `qAndGateBytes` / `kvNewBytes` / `scratchBytes` (`128 KiB < 205312`) / `attnOutBytes`; `activeBlocks.length = 129`; `activeBlocks = []`; a duplicated block; a block that starts past `kvSeqLen + batchTokens`; `kvSeqLen + batchTokens > maxKvSeqLen`; `treeMask[0][1] = true`; `layerIdx = 10`. `lowerQsaFlashModule` returns `none` on the overlapping layout, a zero batch, 129 active blocks, `activeBlockCount = 0`, `kvSeqLen + batchTokens > maxKvSeqLen`, and an undersized scratch.
  - **Unchecked (TCB):** the CDSP leaf `linfer_hvx_qsa_block4_flash` (`c/linfer_abi.h`, unchanged), the HVX unit, and the host's duty to validate `planQsaStep` before writing `active_blocks` and `tree_mask`. The caller and the C leaf must keep `vtcm_base` 128 B aligned, `active_blocks` in range and pairwise distinct, and `tree_mask` a valid causal matrix. The CPU reference checks an independent two-pass dense softmax against the block-4 online softmax (RoPE on the leading `ropeDim`, RMS QK-Norm, sigmoid gate, cached history visible when `kvSeqLen > 0`), not the quantized HVX tile format.
  - **Outside scope:** on-device `≥ 350 tok/s` `pp512` prefill, `hexagon-sim` cosine similarity, the indexer that chooses the 128 blocks, and any new C. `c/` and `TRUSTED.md` are not modified.

- **Host enforcement:** `linfer-cpu-test` fails unless `evalQsaDense?` and `evalQsaOnlineFlash?` agree within `1e-5` and stay finite on the sequential mask, the `M = 4` MTP mask, and a `kvSeqLen = 4` history prefix (block 0 cached, block 1 the new MTP tile), rewriting an unselected KV block does not change the output, and a non-causal mask is refused. `linfer-hexagon-emit qsa` fails unless the lowered module passes `isFreestandingHexagonModule` (`0 alloca`, `0` globals, only `cdspLeafExterns`).

## Host reference mask for Qwen4

Base `23b210e`. In `LeanInfer/Host/Runtime.lean`, the production host
indexer ranks **512 complete groups** of four keys for a budget of 2048.
The last zero to three visible tokens form a separate partial group.
The earlier 128-block DSP planning example above does not implement this
production limit. A DSP plan must account for the tail separately.

At 2052 tokens with increasing scores, group zero drops out and keys
4 through 2051 are visible. At 2055 tokens, the same full groups and
three additional tail keys are visible. Reserving one of the 512 slots
for the tail would incorrectly drop four keys in both cases.

For finite nonnegative scores the host ranks in descending order with
lower group indices first on ties. PyTorch topk can choose differently
on ties. The host audit covers `qsaFutureHidden`, `qsaTailVisible` and
`qsaCompleteGroup` for arbitrary selections. Ranking itself and the
indexer's numerical scores remain outside these proofs.

`linfer-host-test` checks increasing scores across the transition, future
masking and ties. For an independent check, run the following from the
repository root after a host build with the offline reference stack
in [BF16_STREAM.md](../docs/BF16_STREAM.md).

```sh
lake env lean --run tests/qsa_ids.lean > qsa-ids.txt
python3 tests/qsa_reference.py qsa-ids.txt
```

This checks exact position sets using distinct synthetic scores. It
does not measure attention values or the quality of a checkpoint.
