# Trusted code

Everything `lean-infer` trusts and does not prove in the pure Lean 4 kernel is listed here.
Every C/header file under `c/` must appear here with its exact line count, verified mechanically by `linfer lint`.

`linfer lint` also enforces `0 sorry` / `0 sorryAx`, `0 native_decide` (`0 ofReduceBool`),
`0 trustCompiler`, and strict Core `layering` (`LeanInfer` core links `0 import Lean`, zero proof modules,
and zero vendor-specific accelerator backends by default).

## Trusted by every Lean program and native build

The Lean 4 (`v4.36.0`) kernel, compiler, and runtime (`libleanrt.a`), `Th0rgal/lean-sys`,
`Th0rgal/lean-native` (`LLVMAst`), `clang` / Qualcomm Hexagon LLVM (`hexagon-clang`), Linux / Android
FastRPC (`libcdsprpc.so`), and target hardware (`SM8750` Hexagon CDSP v79, ARM64 CPU).

## Leaf CDSP / Host C ABI Header

`c/linfer_abi.h`, 108 lines, fnv1a64=0xa838635fd3f44abd

- **Does:** Declares the 8 closed CDSP leaf micro-kernel C prototypes (`linfer_hvx_rmsnorm_fwht`,
  `linfer_hmx_gemm_qtile`, `linfer_hvx_moe_route_topk`, `linfer_hvx_swiglu_fwht`,
  `linfer_hvx_hc_weighted_accum`, `linfer_hmx_deltanet_chunk`, `linfer_hvx_qsa_block4_flash`,
  `linfer_vtcm_dma_transfer`) corresponding 1-to-1 to `LeanInfer/Hexagon/ABI.lean` (`cdspLeafExterns`).
- **Trusted:** Each leaf C prototype matches the exact pointer/32-bit integer calling convention emitted
  by `LeanInfer.Hexagon.Lower` into `hexagon-unknown-none-elf` `LLVMModule`s.
- **Not tested:** On-device QuRT user-DMA cycle timing and HMX crouton execution (delivered and verified
  in Waves 2–4).

## Unchecked model gap (Wave 2)

The Wave 2 theorems (`LeanInfer/Proofs/SwizzleProofs.lean`, `LeanInfer/Proofs/Wave2Proofs.lean`) are
about the Float-free integer models in `LeanInfer/Pack/SwizzleMath.lean`. The following links are
**not** proved and are trusted, or checked only by executable tests:

- **Float reference vs. integer model.** `LeanInfer.Cpu.fwhtStage` / `fwhtNormalized?`
  (`LeanInfer/Cpu/RefEval.lean`) apply the same butterflies as `HVec.fwht` in IEEE `Float`, then scale
  by `1 / √(2^k)`. The normalization (total `1 / 2^k` across weights and activations, i.e.
  `1 / √(2^k)` per side), the irrational factor and all Float rounding are outside the model.
  Evidence: `linfer-cpu-test` FWHT involution checks only.
- **Float row scales.** The contracts use an exact `Int` row scale. On disk each group-64 row scale
  is an IEEE binary16 value (`TileRef.fp16Bits` / `fp16ToFloat`); FP16 rounding is not modeled.
- **CPU codec vs. pure codec.** `TileRef.packGroup64` / `unpackGroup64` and
  `TileRef.groupPlaneOffset` are intended to equal `packHq{2,3,4}Group64` / `storageIdx`; this is
  checked by `linfer-cpu-test` byte-exactness and `SwizzleParity` (decoded real `HQ4` bytes), not by
  a refinement proof.
- **Hexagon C leaf kernels.** `linfer_hmx_gemm_qtile` and the other 7 leaf kernels exist only as
  prototypes in `c/linfer_abi.h`. When implemented they are trusted C code, related to
  `hmxStorageRowDot` / `multiSuperTileGemvHmx` by the deferred one-layer parity gate (cosine
  `>= 0.9995`) only.
