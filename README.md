# `lean-infer`

Formally verified bare-metal LLM inference compiler and runtime in Lean 4 (`v4.36.0`), built on [`Th0rgal/lean-sys`](https://github.com/Th0rgal/lean-sys) and [`Th0rgal/lean-native`](https://github.com/Th0rgal/lean-native).

`lean-infer` separates **declarative model plugins** (`LeanInfer/Models/*`, e.g., `Qwen4-35B-A3B + 20B Engram + blk.40 MTP`) from **opt-in hardware backend targets** (`LeanInferHexagon`, `LeanInferCpu`, `LeanInferMetal`, `LeanInferCuda`), statically proving on-chip SRAM/VTCM ping-pong DMA disjointness, 32-bit CDSP `< 2 GiB` (`1920 MiB`, signed-`i32`-safe) FastRPC VA bank bounds, zero-straddle 4 KB UFS `O_DIRECT` flash-page lookups, and zero-allocation freestanding CDSP `LLVMAst` codegen (`0 sorryAx`, `0 native_decide`, zero Rust, line + FNV-1a-64 content-locked minimal C TCB in [`TRUSTED.md`](TRUSTED.md)).

**Status:** Waves 1–2 done (Wave 2 parity/PPL deferred). Wave 3 parts 1–3 merged (`7004d79`); remaining Wave 3 and Waves 4–6 are blocked on Qwen4 weights, Hexagon SDK / `hexagon-sim`, and Motorola Razr 60 Ultra (`SM8750`). See [`ROADMAP.md`](ROADMAP.md).

## Modular Lake Targets

| Target | Default | Purpose |
| :--- | :---: | :--- |
| `LeanInfer` & `linfer` | **Yes** (`@[default_target]`) | Clean inference IR (`BlockGraph`), declarative model specs (`Qwen4`), static SRAM/VA-bank/`O_DIRECT` planner, plain Lean 4 contracts (`Spec.lean`), and `TRUSTED.md` linter (`0 import Lean`). |
| `LeanInferHexagon` | Opt-in | Qualcomm Hexagon CDSP (`v79` / `v81`) freestanding `hexagon-unknown-none-elf` `LLVMAst` emitter and admission gate. |
| `LeanInferCpu` | Opt-in | Executable ARM64 / host CPU reference kernels (RMSNorm, Walsh-Hadamard `FWHT`, quantized tile GEMM, DeltaNet, QSA) for differential validation. |
| `LeanInferMetal` | Opt-in | Apple Silicon Metal 3.0 backend plugin profile. |
| `LeanInferCuda` | Opt-in | NVIDIA CUDA PTX 8.0 backend plugin profile. |
| `LeanInferProofs` | Opt-in | Pure-kernel soundness theorems (`0 sorryAx`), two-sided regression mutants, and `#verify_lean_infer_axioms_all`; `LeanInferAudit` audits every executable closure. |
| `LeanInferAudit` | Opt-in | Whole-tree axiom audit: one root per executable closure plus the backend libraries (`lake build LeanInferAudit`). |
| `LeanInferPacker` | Opt-in | Offline `BF16 + Hessian → .linfer` packer: safetensors / importance-matrix readers, Hessian-aware group-64 quantization, memory-bounded container emitter (`lake build LeanInferPacker`). |
| `LeanInferHost` | Opt-in | Host runtime: `O_DIRECT` Engram row reader and async prefetcher, linked to the `TRUSTED.md`-locked `c/linfer_host_shim.c` (`lake build LeanInferHost`). |

## License

MIT — see [`LICENSE`](LICENSE).
