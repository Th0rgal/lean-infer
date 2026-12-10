# Spec Card — Wave 4 (part 1): VTCM-pinned 1 MB Gated DeltaNet

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w4-deltanet` off `origin/main` at `13432a5` (PR #8).
- **Files**
  - `LeanInfer/Contracts/DeltaNet.lean` (VTCM layout + causal chunk plan; `0 import Lean`)
  - `LeanInfer/Proofs/DeltaNetProofs.lean` (kernel proofs, Qwen4 `pp512` / `M = 4` traces, mutant refutations)
  - `LeanInfer/Cpu/DeltaNetRef.lean` (recurrent vs chunked WY vs MTP-tree CPU reference)
  - `LeanInfer/Hexagon/Lower.lean` (`lowerDeltaNetChunkModule`, closed ABI)
  - `LeanInfer/Hexagon/EmitCli.lean` (`linfer-hexagon-emit deltanet` freestanding gate)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferCpu.lean`, `LeanInfer/Cpu/CpuTestCli.lean`, `LeanInfer/Proofs/HexagonFreestandingProofs.lean`

### Spec Card: `LeanInfer.Contracts.DeltaNet` (`feat/w4-deltanet`, `LeanInfer/Contracts/DeltaNet.lean`, `LeanInfer/Proofs/DeltaNetProofs.lean`, `LeanInfer/Hexagon/Lower.lean`)

- **Intent & violation harm:** One Gated DeltaNet layer keeps a 1 MB recurrent state, a `conv1d` ring, a QKV scratch, and an attention output inside 8 MB of VTCM. A broken layout lets the HMX update overwrite the `conv1d` ring or the attention output. A non-causal MTP parent lets token `i` read a state that has not been written yet.

- **Requirement mapping:**
  - `R1` (8 MB VTCM, four regions pairwise disjoint, 128 B aligned, non-empty, `endOff ≤ vtcmTotalBytes`, `vtcmTotalBytes < 2^31`) → `DeltaNetVtcmConfig.valid`, `deltanet_vtcm_regions_disjoint`
  - `R2` (`stateBytes = 1024 * 1024` and all four BF16 floors: `stateMinBytes`, `convStateMinBytes`, `qkvScratchMinBytes`, `attnOutMinBytes`) → `DeltaNetVtcmConfig.valid`, `deltanet_state_fits_1mb`
  - `R3` (`0 < numLayers`, `0 < numQkHeads ≤ numValHeads`, `numValHeads % numQkHeads = 0`, `0 < headDim`, `1 ≤ maxChunkTokens ≤ 512`, `convKernelSize = 4`) → `DeltaNetVtcmConfig.valid`
  - `R4` (a chunk plan is accepted only when `1 ≤ chunkTokens ≤ maxChunkTokens`, `layerIdx < numLayers`, and every `treeParentIdx[i] ≤ i`) → `planDeltaNetChunk`, `deltanet_plan_causal`
  - `R5` (`linfer_cdsp_deltanet_chunk` is parameterized by `chunkTokens` and calls `linfer_hmx_deltanet_chunk` (`cdspLeafExterns[5]`) with 128 B byte GEPs of `state_1mb`, `conv_state`, `qkv_z_ab`, `attn_out` from `vtcm_base`, plus `conv_a_dt_norm_w` and the runtime `tree_parent_idx` buffer) → `deltaNetChunkFn`, `lowerDeltaNetChunkModule`
  - `R6` (lowering refuses an invalid `cfg`, `chunkTokens = 0`, a chunk past `maxChunkTokens`, or a VTCM/dimension/`chunkTokens` above `2^31 - 1`. It does not take `layerIdx` or `parents`) → `lowerDeltaNetChunkModule`, `lowerDeltaNetChunkModule_sound`

- **Verification / runtime boundary:** `lowerDeltaNetChunkModule target cfg chunkTokens` does not see `layerIdx` or `tree_parent_idx`. The host MUST validate `planDeltaNetChunk cfg layerIdx parents` (which enforces `deltanet_plan_causal` and `layerIdx < numLayers`) before it populates `tree_parent_idx` and DMAs the active layer's state into `vtcm_base + stateBase`. Convention: `treeParentIdx[i] = i` reads the state carried from the previous token; `treeParentIdx[i] < i` is an MTP branch from that earlier token.

- **Reachable positive trace:** `planDeltaNetChunk qwen4DeltaNetCfg 0 pp512Parents` returns one 64-token tile of the `8 × 64` `pp512` schedule (`treeParentIdx[i] = i`) on layer 0 (`qwen4_pp512_trace`). `planDeltaNetChunk qwen4DeltaNetCfg 29 mtp4Parents` returns the `M = 4` tree `[0, 0, 0, 2]` on layer 29 (`qwen4_mtp4_trace`). `lowerDeltaNetChunkModule qwen4DeltaNetCfg 64` returns `some` (`qwen4DeltaNetLower_nonvacuous`). BF16 floors: state `32 * 128 * 128 * 2 = 1048576`, conv `49152`, qkv scratch `64 * 24704 = 1581056`, attn out `64 * 8192 = 524288`. Layout uses `3.56 MB ≤ 8 MB`.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `deltanet_vtcm_regions_disjoint`, `deltanet_state_fits_1mb`, `deltanet_plan_causal`, `lowerDeltaNetChunkModule_sound`. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** `conv_state` overlapping the pinned state; state base not 128 B aligned; `numValHeads = 64` (BF16 state would be 2 MB); undersized `convStateBytes` / `qkvScratchBytes` / `attnOutBytes`; `treeParentIdx[1] = 2`; `chunkTokens = 0`; `layerIdx = 30`. `lowerDeltaNetChunkModule` returns `none` on the overlapping layout, a zero chunk, a chunk past `maxChunkTokens`, and an undersized `qkv_z_ab`.
  - **Unchecked (TCB):** the CDSP leaf `linfer_hmx_deltanet_chunk` (`c/linfer_abi.h`, unchanged), the HMX unit, and the host's duty to validate `planDeltaNetChunk` before writing `tree_parent_idx`. The CPU reference checks the float recurrence against the singularity-free WY product (`Tⱼⱼ = betaⱼ`, no division by `decayⱼ`; `decay = 0` resets memory), not the quantized HMX tile format.
  - **Outside scope:** on-device `≥ 350 tok/s` `pp512` prefill, `hexagon-sim` cosine similarity, the 10 QSA layers, and any new C. `c/` and `TRUSTED.md` are not modified.

- **Host enforcement:** `linfer-cpu-test` fails unless the recurrent form, the chunked WY form, and the sequential tree agree within `1e-5` on both `deltaRefToks` (a `decay = 0` reset and a `decay = 1e-6` token) and `deltaRefZeroDecayToks`, those outputs are finite, the branch `[0, 0, 1, 0]` differs from the sequential trace, and a future parent is refused. `linfer-hexagon-emit deltanet` fails unless the lowered module passes `isFreestandingHexagonModule` (`0 alloca`, `0` globals, only `cdspLeafExterns`).
