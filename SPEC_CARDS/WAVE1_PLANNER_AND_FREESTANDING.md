# Spec Card — Wave 1: Static VTCM Arena, `< 2 GiB` VA-Bank, 4K `O_DIRECT` & Freestanding CDSP Lowering

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 1 (Post-Early-Quorum & Closeout-Quorum Hardened Freeze)
- **Quorum Provenance**:
  - Early Quorum: `2f00a42d-fb15-4763-b6b3-fe864feba3f1` (`muse-code/muse-wonder-1.0`, `F1`–`F16`) + `df82df05-324e-4ade-b01c-ff237a95388f` (`antigravity / gemini-4-carbon`) + ground-truth `Qwen/Qwen4-35B-A3B/config.json` & GGUF Shards 1/2
  - Closeout Quorum (`Th0rgal/lean-infer#1`): `630d9756-bce0-42ed-8087-37f08ed8d7fd` (`antigravity / gemini-4-carbon`, `F1`–`F6`) + `a7d4af93-78f8-46e4-a4cb-46b17b169f29` (`muse-code/muse-wonder-1.0`, `N0`–`N5`) + `7a1a266c-67d3-41d0-95e9-b1fb26b3c6b1` (`anthropic/claude-fable-5-2`); `quorum: degraded` logged on OpenAI/Astra seat (`remote_quota` on `codex/gpt-6.2-astra` `c8f54440`, `github-copilot/gpt-6-astra` `010388e7`, `openai/gpt-6.1-sol` `6cf61768`).
- **Covered Files**:
  - `LeanInfer/IR/BlockGraph.lean` (`64x64` 4-tile 128B-aligned HMX super-tiles with inline `128 B` FP16 group-64 scales, `M=1..8` decode tree, `B=1..64` 4-stream HC prefill)
  - `LeanInfer/Targets/TargetProfile.lean` (`sm8750-hexagon-v79`: 8 MiB VTCM, 128B HVX guard bands, `1920 MiB < 2^31` signed-`i32`-safe VA window)
  - `LeanInfer/Planner/{SramArena,VaBanks,DirectIo}.lean`
  - `LeanInfer/Models/Qwen4.lean` (`vocab=248320`, 4-stream Hyper-Connections `4x2048`, `(1+w)` RMSNorm, QSA `16Q/2KV/d=256/rope=64` + block-4 indexer, GDN `32V/16QK/d=128/k=4`, `sharedIntermDim=512`, 16-head `160003584x128` Engram @ `blk.1`, `blk.40` MTP `eh_proj`)
  - `LeanInfer/Spec.lean`
  - `LeanInfer/Hexagon/{ABI,Lower,EmitCli}.lean` + `c/linfer_abi.h` (8-micro-kernel CDSP ABI)
  - `LeanInfer/Cpu/{RefEval,TileRef}.lean`
  - `LeanInfer/Lint/TrustedGate.lean` (nested comment/string lexer, `public/private/meta import` Core layering gate, `.o/.elf/.skel` native artifact trap, line + FNV-1a-64 TCB lock)

## 1. Plain-Lean Domain Requirements

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **8 MiB VTCM bounds, 128B HVX guard bands, ordered step range, prologue load & wait/prefetch DMA ping-pong** | `SramArenaSound` (`LeanInfer/Spec.lean`) | All 5 regions fit inside `target.sramBytes` and `< 2^31`, are 128B-aligned and separated by `>= 128 B` guard bands; prologue loads slot 0 into `dmaPingA` on channel 0; `pingPongSteps.map (·.stepIdx) = List.range numActiveExperts`; every step `k` waits on channel `k % 2`, prefetches `k + 1` on channel `(k + 1) % 2` iff `k + 1 < N`, and writes DMA strictly separated from compute, residual, DeltaNet state, and QSA scratch. |
| **1-to-1 tensor packing, pairwise bank & host-file non-overlap, `< 2^31` signed-`i32` safety & `rpcmem` conservation** | `VaBankPlanSound` (`LeanInfer/Spec.lean`) | Exact `plan.bindings.map ... = tensors.map ...` 1-to-1 tensor↔binding match, `Nodup` bank IDs, `List.Pairwise BanksDisjointInFile plan.banks`, 4096B alignment of both `hostFileOffset` and `totalBytes`, exact `pinnedBytes` (`<= maxPinnedRpcmemBytes`) and `totalBytes` sums, `< 2^31` 32-bit bank ceiling, and `List.Pairwise` non-overlapping bindings per bank. |
| **3-leg 4096B `O_DIRECT` alignment, exact `rowIdx` slot math, payload-vs-scale/CRC separation & whole-file adequacy** | `DirectIoReadSound` (`LeanInfer/Spec.lean`) | `bufferAlign`, `pageOffset`, and `byteLen` (`= 4096`) are nonzero multiples of 4096 B; `rowsPerPage * (rowPackedBytes + scaleBytesPerRow) + headerBytes <= pageBytes`; `slotByteOff + slotByteLen <= rowsPerPage * rowPackedBytes` (`[0, 3840)` disjoint from `[3840, 4096)` scales + CRC32); `fileTotalBytes` covers all `ceil(numRows / rowsPerPage)` pages. |
| **Zero-`alloca`, zero-global, declared-extern freestanding CDSP `LLVMModule`** | `FreestandingCDSPModuleSound` (`LeanInfer/Spec.lean`) | Exact `hexagon-unknown-none-elf` triple & 32-bit data layout, `globals = []`, `Nodup` `m.externs ⊆ allowedExterns`, zero `.alloca`, and every `.call` matches an internal `m.fns` function or an explicitly declared `m.externs` entry with exact return & parameter types. |

## 2. Epistemic Partition (Wave 1 Gate — 23 Audited Pure-Kernel Theorems)

- **Proved (`kernel-checked`, `0 sorryAx`, `0 native_decide`, audited by `#verify_lean_infer_axioms`)**:
  - `slicesDisjoint_symm` (`LeanInfer/Proofs/Basic.lean`)
  - `planSramArena_sound` & `qwen4HexagonVtcm_sound` (`LeanInfer/Proofs/SramProofs.lean`)
  - `planVaBanks_sound` & `planVaBanks_sample_nonvacuous` (`LeanInfer/Proofs/VaBankProofs.lean`)
  - `planEngramPageRead_sound` & `qwen4EngramSample_nonvacuous` (`LeanInfer/Proofs/DirectIoProofs.lean`)
  - `isFreestandingHexagonModule_iff_sound`, `lowerFusedLayerModule_sound` & `qwen4HexagonLower_nonvacuous` (`LeanInfer/Proofs/HexagonFreestandingProofs.lean`)
- **Counterexample / Mutant-Refuted (`LeanInfer/Proofs/Mutants.lean` — 13 two-sided mutants)**:
  - `overlappingPingPongMutant_not_sound`, `missingGuardBandMutant_not_sound` & `wrongPrefetchChannelMutant_not_sound`
  - `aliasedBankBindingsMutant_not_sound`, `forgedPinnedBytesMutant_not_sound`, `signedI32OverflowBankMutant_not_sound` & `forgedHostOffsetMutant_not_sound`
  - `wrongSlotDirectIoMutant_not_sound`, `unalignedBufferDirectIoMutant_not_sound` & `clobberingMetadataDirectIoMutant_not_sound`
  - `allocaInHexagonMutant_rejected`, `unlistedExternHexagonMutant_rejected` & `undeclaredExternHexagonMutant_rejected`
- **Tested (`linfer self-test`, `linfer-cpu-test`, `linfer-hexagon-emit | clang -target hexagon-unknown-none-elf`)**:
  - 58 CPU differential self-tests in `LeanInfer/Cpu/TileRef.lean` (`fwhtNormalized?` involution up to `dim = 2048`, `(1+w)` RMSNorm, IEEE-754 FP16 `Inf`/`NaN` codec, `64x64` 4-tile `HQ4`/`HQ3_HAD`/`HQ2_HAD` exact `BlockGraph.tiledBytes` inline-FP16-scale roundtrip & `.fullVector` Hadamard-GEMM invariance, and `HQ_PAGE` 4096B CRC32 + `pageIdx` Engram flash-page extraction)
  - Freestanding Hexagon VLIW packet assembly codegen (`linfer_cdsp_fused_layer_step`)
- **Unchecked (TCB — line + FNV-1a-64 locked in [`TRUSTED.md`](../TRUSTED.md))**:
  - Lean 4.36 kernel, `lean-sys`, `lean-native` `LLVMAst`, `c/linfer_abi.h` 8-kernel C ABI header, `clang` / `hexagon-clang`, Linux `O_DIRECT` + QuRT FastRPC drivers.
