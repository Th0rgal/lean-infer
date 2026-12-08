# Spec Card — Wave 1: Static VTCM Arena, `< 2 GiB` VA-Bank, 4K `O_DIRECT` & Freestanding CDSP Lowering

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 1 (Post-Early-Quorum Hardened Specification Freeze)
- **Early Quorum Provenance**:
  - `2f00a42d-fb15-4763-b6b3-fe864feba3f1` (`muse-code/muse-wonder-1.0`, 16 systems/memory/TCB findings `F1`–`F16` integrated)
  - `df82df05-324e-4ade-b01c-ff237a95388f` (`antigravity / gemini-4-carbon`, 6 numerical/Qwen4/ABI findings integrated)
  - Direct ground-truth GGUF Shard 1/2 & `Qwen/Qwen4-35B-A3B/config.json` verification
- **Covered Files**:
  - `LeanInfer/IR/BlockGraph.lean` (4-tile 128B-aligned HMX super-tiles, `M=1..8` decode tree, `B=1..64` 4-stream HC prefill)
  - `LeanInfer/Targets/TargetProfile.lean` (`sm8750-hexagon-v79`: 8 MiB VTCM, 128B HVX guard bands, `1920 MiB < 2^31` signed-`i32`-safe VA window)
  - `LeanInfer/Planner/{SramArena,VaBanks,DirectIo}.lean`
  - `LeanInfer/Models/Qwen4.lean` (`vocab=248320`, 4-stream Hyper-Connections `4x2048`, `(1+w)` RMSNorm, QSA `16Q/2KV/d=256/rope=64` + block-4 indexer, GDN `32V/16QK/d=128/k=4`, `sharedIntermDim=512`, 16-head `160003584x128` Engram @ `blk.1`, `blk.40` MTP `eh_proj`)
  - `LeanInfer/Spec.lean`
  - `LeanInfer/Hexagon/{ABI,Lower}.lean` + `c/linfer_abi.h` (8-micro-kernel CDSP ABI)
  - `LeanInfer/Lint/TrustedGate.lean` (nested comment/string lexer, zero self-exemption, line + FNV-1a-64 TCB lock)

## 1. Plain-Lean Domain Requirements

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **8 MiB VTCM bounds, 128B HVX guard bands, prologue load & wait-barrier DMA ping-pong** | `SramArenaSound` (`LeanInfer/Spec.lean`) | All 5 regions fit inside `target.sramBytes` and `< 2^31`, are 128B-aligned and separated by `>= 128 B` guard bands; prologue loads slot 0 into `dmaPingA` on channel 0; every step `k` waits on channel `k % 2` before reading `computeReadSlice`, prefetches `k + 1` iff `k + 1 < N`, and writes DMA strictly separated from compute, residual, DeltaNet state, and QSA scratch. |
| **1-to-1 tensor packing, pairwise bank non-overlap, `< 2^31` signed-`i32` safety & `rpcmem` conservation** | `VaBankPlanSound` (`LeanInfer/Spec.lean`) | Exact `plan.bindings.map ... = tensors.map ...` 1-to-1 tensor↔binding match, `Nodup` bank IDs, exact `pinnedBytes` (`<= maxPinnedRpcmemBytes`) and `totalBytes` sums, 4096B bank alignment, `< 2^31` 32-bit bank ceiling, and `List.Pairwise` non-overlapping bindings per bank. |
| **3-leg 4096B `O_DIRECT` alignment, exact `rowIdx` slot math & whole-file adequacy** | `DirectIoReadSound` (`LeanInfer/Spec.lean`) | `bufferAlign`, `pageOffset`, and `byteLen` (`= 4096`) are nonzero multiples of 4096 B; `pageOffset`, `inPageSlot`, `slotByteOff` (`slotAlignBytes`-aligned), and `slotByteLen` match `rowIdx` arithmetic identically; `fileTotalBytes` covers all `ceil(numRows / rowsPerPage)` pages. |
| **Zero-`alloca`, zero-global, duplicate-free freestanding CDSP `LLVMModule`** | `FreestandingCDSPModuleSound` (`LeanInfer/Spec.lean`) | Exact `hexagon-unknown-none-elf` triple & 32-bit data layout, `globals = []`, `Nodup` allowlisted externs, zero `.alloca`, and every `.call` matches an internal `m.fns` function or an exact signature-verified `cdspLeafExterns` entry. |

## 2. Epistemic Partition (Wave 1 Gate)

- **Proved (`kernel-checked`, `0 sorryAx`, `0 native_decide`, audited by `#verify_lean_infer_axioms`)**:
  - `planSramArena_sound` & `qwen4HexagonVtcm_sound` (`LeanInfer/Proofs/SramProofs.lean`)
  - `planVaBanks_sound` (`LeanInfer/Proofs/VaBankProofs.lean`)
  - `planEngramPageRead_sound` & `qwen4EngramSample_nonvacuous` (`LeanInfer/Proofs/DirectIoProofs.lean`)
  - `isFreestandingHexagonModule_iff_sound` & `lowerFusedLayerModule_sound` (`LeanInfer/Proofs/HexagonFreestandingProofs.lean`)
- **Tested (`linfer self-test`, `linfer-cpu-test`, `linfer-hexagon-emit | clang -target hexagon-unknown-none-elf`)**:
  - 56 CPU differential self-tests in `LeanInfer/Cpu/TileRef.lean` (`fwhtNormalized?` involution, `(1+w)` RMSNorm, 4-tile `HQ4`/`HQ3_HAD`/`HQ2_HAD` super-tile pack/unpack/Hadamard-GEMM, and `HQ_PAGE` 4096B CRC32 Engram flash-page extraction)
  - Freestanding Hexagon VLIW packet assembly codegen (`linfer_cdsp_fused_layer_step`)
- **Counterexample / Mutant-Refuted (`LeanInfer/Proofs/Mutants.lean`)**:
  - `overlappingPingPongMutant_not_sound` & `missingGuardBandMutant_not_sound`
  - `aliasedBankBindingsMutant_not_sound`, `forgedPinnedBytesMutant_not_sound` & `signedI32OverflowBankMutant_not_sound`
  - `wrongSlotDirectIoMutant_not_sound` & `unalignedBufferDirectIoMutant_not_sound`
  - `allocaInHexagonMutant_rejected` & `unlistedExternHexagonMutant_rejected`
- **Unchecked (TCB — line + FNV-1a-64 locked in [`TRUSTED.md`](../TRUSTED.md))**:
  - Lean 4.36 kernel, `lean-sys`, `lean-native` `LLVMAst`, `c/linfer_abi.h` 8-kernel C ABI header, `clang` / `hexagon-clang`, Linux `O_DIRECT` + QuRT FastRPC drivers.
