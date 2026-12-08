# Spec Card — Wave 1: Static VTCM Arena, 32-Bit VA-Bank, 4K `O_DIRECT` & Freestanding CDSP Lowering

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 1 (`main` bootstrap → Wave 1 certification PR)
- **Covered Files**:
  - `LeanInfer/IR/BlockGraph.lean`
  - `LeanInfer/Targets/TargetProfile.lean`
  - `LeanInfer/Planner/{SramArena,VaBanks,DirectIo}.lean`
  - `LeanInfer/Models/Qwen4.lean`
  - `LeanInfer/Spec.lean`
  - `LeanInfer/Hexagon/{ABI,Lower}.lean`
  - `LeanInfer/Lint/TrustedGate.lean`
  - `LeanInfer/Proofs/*`

## 1. Plain-Lean Domain Requirements

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **Static 8 MiB VTCM bounds, 128B alignment & DMA ping-pong disjointness** | `SramArenaSound` (`LeanInfer/Spec.lean`) | All 5 SRAM regions fit inside `target.sramBytes` (`8 MiB` on Hexagon v79), are 128B-aligned and pairwise disjoint, and every async DMA write slice is strictly disjoint from concurrent HMX compute, residual activations, pinned 1 MiB DeltaNet state, and QSA scratch. |
| **32-bit CDSP `<= 3.5 GiB` VA bank window & `rpcmem` ceiling** | `VaBankPlanSound` (`LeanInfer/Spec.lean`) | Every weight tensor is mapped to a 128B-aligned slice inside a bank of `totalBytes <= target.vaWindowBytes` (`3.5 GiB`), and total `.pinnedRpcmem` bytes never exceed `target.maxPinnedRpcmemBytes`. |
| **Zero-straddle 4 KB UFS `O_DIRECT` flash page reads (Engram 20B)** | `DirectIoReadSound` (`LeanInfer/Spec.lean`) | Every n-gram read offset and length is a nonzero multiple of 4096 B, reads a single 4 KB flash page (`byteLen = hook.pageBytes`), contains the target n-gram slot in-bounds, and stays within `fileTotalBytes`. |
| **Zero-`alloca`, zero-GC freestanding CDSP `LLVMModule` emission** | `FreestandingCDSPModuleSound` (`LeanInfer/Spec.lean`) | Emitted `LLVMModule` carries exact `hexagon-unknown-none-elf` triple & 32-bit data layout, contains zero `.alloca` instructions, and calls only internal functions or signature-verified `cdspLeafExterns`. |

## 2. Epistemic Partition (Wave 1 Target)

- **Proved (`kernel-checked`, `0 sorryAx`, `0 native_decide`, audited by `#verify_lean_infer_axioms`)**:
  - `planSramArena_sound` & `qwen4HexagonVtcm_sound`
  - `planVaBanks_sound`
  - `planEngramPageRead_sound`
  - `isFreestandingHexagonModule_sound` & `lowerFusedLayerModule_freestanding_and_roundtrip`
- **Counterexample / Mutant-Refuted (`LeanInfer/Proofs/Mutants.lean`)**:
  - `overlappingPingPongMutant_not_sound` (DMA writes into active `computeReadSlice`)
  - `vaWindowOverflowMutant_not_sound` (bank exceeds 3.5 GiB 32-bit CDSP VA limit)
  - `straddling4kDirectIoMutant_not_sound` (unaligned `IQ4_NL`-style row straddling two 4 KB UFS pages)
  - `allocaInHexagonMutant_rejected` (freestanding gate rejects stack `.alloca` and `malloc` externs)
- **Unchecked (TCB — listed in [`TRUSTED.md`](../TRUSTED.md))**:
  - Lean 4.36 kernel, `lean-sys`, `lean-native` `LLVMAst`, `c/linfer_abi.h` leaf C ABI header, `clang` / `hexagon-clang`, Linux/Android `O_DIRECT` + QuRT FastRPC drivers.
- **Outside Scope (Wave 1)**:
  - Offline `BF16 + Hessian -> HQ2_HAD / HQ_PAGE` weight compiler & 1-layer numerical parity (Wave 2).
  - On-device persistent FastRPC `rpcmem` doorbell + fused MoE execution on Razr 60 Ultra (Wave 3).
  - HMX chunked WY Gated DeltaNet & VTCM QSA FlashAttention kernels (Wave 4).
  - In-CDSP `blk.40` MTP draft-tree speculative verification & `LeanSys.Http` server (Wave 5).
  - `omarchnix` / SideSystem NixOS service & `Th0rgal/orb` Android cutover (Wave 6).
