# Spec Card — Wave 3 (part 5): VTCM-fused MoE ping-pong

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/w3-vtcm-moe` off `origin/main` at `59d104f`. Review `3e465afe` fixes are on this branch.
- **Files**
  - `LeanInfer/Contracts/VtcmMoe.lean` (schedule contract; `0 import Lean`)
  - `LeanInfer/Proofs/VtcmMoeProofs.lean` (kernel proofs, Qwen4 trace, mutant refutations)
  - `LeanInfer/Cpu/MoePingPongRef.lean` (sequential vs scheduled CPU reference)
  - `LeanInfer/Hexagon/Lower.lean` (`lowerMoePingPongModule`, closed ABI, no router call)
  - `LeanInfer/Hexagon/EmitCli.lean` (`linfer-hexagon-emit moe` freestanding gate)
  - `LeanInfer.lean`, `LeanInferProofs.lean`, `LeanInferCpu.lean`, `LeanInfer/Cpu/CpuTestCli.lean`

### Spec Card: `LeanInfer.Contracts.VtcmMoe` (`feat/w3-vtcm-moe`, `LeanInfer/Contracts/VtcmMoe.lean`, `LeanInfer/Proofs/VtcmMoeProofs.lean`, `LeanInfer/Hexagon/Lower.lean`)

- **Intent & violation harm:** One fused MoE layer keeps two 2 MB expert-weight slots and an activation scratch inside 8 MB of VTCM. A broken layout lets DMA overwrite the slot HVX/HMX is reading, DMA the wrong DDR bank, or compute an expert whose DMA was never waited. A discarded router return code would pretend a static schedule was the runtime top-K.

- **Requirement mapping:**
  - `R1` (8 MB VTCM, two 2 MB slots, pairwise disjoint from each other and from the activation scratch, 128 B aligned, non-empty, inside VTCM) → `MoePingPongConfig.valid`, `vtcm_regions_disjoint`
  - `R2` (`1 ≤ topK ≤ numExperts`, `1 ≤ maxBatchTokens ≤ 8`, `expertWeightBytes ≤ slotBytes` and 128 B aligned) → `MoePingPongConfig.valid`
  - `R3` (prologue DMA of expert 0, steady DMA(`k+1`)+compute(`k`), epilogue compute of the last expert with no DMA past it; expert ids pairwise distinct) → `buildMoePingPongSchedule`, `expertIdsDistinct` (`eraseDups.length = length`)
  - `R4` (overlapped DMA and compute use different slots) → `pingpong_no_dma_compute_hazard`
  - `R5` (every listed expert is computed once, in order; every DMA names an expert from that list; compute waits on the channel that owns its slot) → `schedule_covers_all_experts`
  - `R6` (DDR offset of expert `e` is `e * expertWeightBytes`, length is `expertWeightBytes`; epilogue is wait-only with `byte_len = 0` and `submit_channel = -1`) → `emitMoeDma`. `linfer_vtcm_dma_transfer` must complete `wait_channel` before returning, so `computeSlot` is ready for `emitMoeCompute`.
  - `R7` (BF16 scratch, `elemBytes = 2`, each buffer `alignUp128 (maxBatchTokens * dim * 2)`, chained `act → scratch → gate → up → down` from `actScratchBase`, sum `≤ actScratchBytes`) → `alignUp128`, `moeActFootprint`, `moePingPongFn`, `lowerMoePingPongModule`
  - `R8` (lowering builds the schedule itself and refuses an invalid `cfg`, non-positive dims, a dim or `numExperts * expertWeightBytes` above `2^31 - 1`, or a scratch sum past `actScratchBytes`) → `lowerMoePingPongModule`
  - `R9` (`linfer_cdsp_moe_pingpong` lowers a pre-routed static top-K schedule; it does not call `linfer_hvx_moe_route_topk` and does not take a router-weight pointer) → `moePingPongFn`, `moeExterns`

- **Reachable positive trace:** `buildMoePingPongSchedule qwen4MoeCfg [0, 3, 7, 11, 19, 40, 100, 255]` returns a schedule of length 9 whose computed experts are that list and whose last step prefetches nothing (`qwen4_schedule_trace`). `lowerMoePingPongModule` on `qwen4MoeCfg` / `qwen4MoeIds` / hidden 2048 / interm 512 (`maxBatchTokens = 1`, so the five BF16 buffers are `14336 ≤ 4 MB`) returns `some` (`qwen4MoeLower_nonvacuous`). Batch 8 of hidden 2048 is `917504` and does not fit the 4 MB scratch; that refusal is the point of `R7`. The schedule proof's `qwen4MoeCfg` stays at batch 8 and is not what the emitter lowers.

- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** `vtcm_regions_disjoint`, `pingpong_no_dma_compute_hazard`, `schedule_covers_all_experts`, `lowerMoePingPongModule_sound`. No `sorry`, `admit`, `axiom`, `native_decide`, or `ofReduceBool`.
  - **Counterexample / mutant-refuted:** overlapping `slotA`/`slotB`; `expertWeightBytes` past one slot; slot base not 128 B aligned; `topK = 0` (also refused by the scheduler); `maxBatchTokens = 9`; duplicate expert ids (`duplicateExpertIds_refuted`, `duplicateExpertIds_lower_none`); `lowerMoePingPongModule` returns `none` on `lowerOverlappingSlotsMutant`, `lowerOverweightExpertMutant`, and `tightScratchMutant` (`actScratchBytes = 8192`; the five BF16 buffers are 14336 bytes).
  - **Unchecked (TCB):** the CDSP leaf kernels (`c/linfer_abi.h`, unchanged), including that `linfer_vtcm_dma_transfer` finishes `wait_channel` before returning, and the QuRT DMA engine. The CPU reference checks arithmetic equivalence of the schedule, not the quantized HMX tile format.
  - **Outside scope:** on-device `lmkd` / `adsp_ssr` gates, `hexagon-sim` cosine similarity, runtime routing, and any new C. `c/` and `TRUSTED.md` are not modified.

- **Host enforcement:** `linfer-cpu-test` fails unless sequential top-K and the ping-pong schedule agree bit-exact on the reference token. `linfer-hexagon-emit moe` fails unless the lowered module passes `isFreestandingHexagonModule` (`0 alloca`, `0` globals, only `cdspLeafExterns`).
