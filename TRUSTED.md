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
