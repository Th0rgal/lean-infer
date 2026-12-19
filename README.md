# `lean-infer`

Formally verified bare-metal LLM inference compiler and runtime in Lean 4 (`v4.37.1`), built on [`Th0rgal/lean-sys`](https://github.com/Th0rgal/lean-sys) and [`Th0rgal/lean-native`](https://github.com/Th0rgal/lean-native).

`lean-infer` separates **declarative model plugins** (`LeanInfer/Models/*`, e.g., `Qwen4-35B-A3B + 20B Engram + blk.40 MTP`) from **opt-in hardware backend targets** (`LeanInferHexagon`, `LeanInferCpu`, `LeanInferMetal`, `LeanInferCuda`), statically proving on-chip SRAM/VTCM ping-pong DMA disjointness, 32-bit CDSP `< 2 GiB` (`1920 MiB`, signed-`i32`-safe) FastRPC VA bank bounds, zero-straddle 4 KB UFS `O_DIRECT` flash-page lookups, and zero-allocation freestanding CDSP `LLVMAst` codegen (`0 sorryAx`, `0 native_decide`, zero Rust, line + FNV-1a-64 content-locked minimal C TCB in [`TRUSTED.md`](TRUSTED.md)).

Full-model quality and folded-device performance require separate receipts. See [the roadmap](ROADMAP.md) and [the transport Spec Card](SPEC_CARDS/CDSP_TRANSPORT.md).

## Extending the toolkit

1. **Hardware profile.** Add a `TargetProfile` in [Targets](LeanInfer/Targets/TargetProfile.lean). Specify the pointer width, SRAM size, guard bands, bank and pinned-memory limits, page alignment and LLVM layout. Check the planner against the new limits. Keep device detection out of the model.
2. **Model.** Declare dimensions and graph operations under [Models](LeanInfer/Models/). Follow Qwen4 for the tensor and layer layout. Supply a packing plan, tokenizer and runtime implementation for new operations, then compare against a CPU reference. A declaration alone does not provide inference kernels.
3. **Backend.** Implement lowering in a separate opt-in Lake target. Reuse the IR and planners, and keep hardware calls in small leaf shims. Hexagon uses [the closed ABI](c/linfer_abi.h). Add proof obligations, a human-readable Spec Card and an audit root for new execution paths. Register each trusted source in [TRUSTED.md](TRUSTED.md) with its line count and FNV-1a-64 digest. Run `linfer lint`.
4. **Host.** Linux and Android use `O_DIRECT`. macOS and iOS request `F_NOCACHE` on each descriptor. A failed request closes the descriptor. Verify cache behavior on the target filesystem. Metal remains a target profile. The optional Linux CUDA build dispatches [quantized bank projections](SPEC_CARDS/CUDA_PROJECTION.md) and can batch [resident routed expert projections](SPEC_CARDS/CUDA_MOE.md). GPU hardware validation is pending.

### CDSP deployment

Build `linfer-hexagon-emit` and run `bash scripts/build-cdsp.sh` with a v79-capable LLVM installation. Set `CLANG` and `LLD` for explicit compiler paths. Install only `liblinfer_cdsp_skel.so` and `linfer-cdsp-bionic` from `.lake/build/cdsp`. The two link stubs are build inputs.

On Android, a Bionic host opens `libcdsprpc.so` directly. Under glibc NixOS set `LINFER_CDSP_BIONIC` to the absolute helper path and expose Android's linker, vendor libraries and FastRPC devices. Set `ADSP_LIBRARY_PATH` to include the skeleton directory. Run `linfer-serve --cdsp` with the model, tokenizer and Engram paths. Check the probe in `/health` before recording any CDSP benchmark. By default, the server may continue on CPU after a failed probe.

For off-device qualification, `LINFER_CDSP_EXPERTS=1` requires a live CDSP handle and sends both routed expert projections through Method 2. Host routing, SwiGLU and combine remain on CPU. This option supports paged and cached experts and logs command counts at session close. See [the expert transport card](SPEC_CARDS/CDSP_EXPERTS.md) for staging costs, mock evidence and limitations. Physical qualification is pending.

## Qwen4 Engram shard

Supply `--engram PATH.hqpage` alongside `--model` for Qwen4-35B-A3B serving, perplexity and tuning. The loader requires the layer-1 PLE anchor and at least 10,922,913,792 bytes for all 16 hash heads. Missing or truncated shards fail before weight preload. The loader verifies CRCs on demand, so keep the full model and shard hashes with quality receipts. See the [Engram Spec Card](SPEC_CARDS/ENGRAM_GUARD.md) for diagnostic fixtures.

## Limiting bank preloads

Use `linfer-serve --model MODEL --engram ENGRAM --preload-limit-mib 2048` to cap the total resident bank payload at 2048 MiB. Each bank rounds up independently to a whole MiB. The loader checks current headroom before each candidate and pages banks that would leave less than 2560 MiB plus 8 MiB staging. A later smaller bank can still fit. With a cap, missing headroom data forces paging. Set the cap to zero to page every bank, including bank zero. This removes resident CDSP weight buffers even if the probe succeeds.

Omit the flag for the original automatic policy. Combining it with `--paged-moe` retains forced paging and applies the cap to any remaining candidates. Monitor actual device memory separately because activations, FastRPC scratch and other processes are outside the [bank budget](SPEC_CARDS/BANK_PRELOAD.md).

For packs with dense weights in several banks, try `--page-expert-banks --preload-limit-mib 3072 --expert-cache-mib 1024`. This forces paging for nonempty banks containing only routed expert projections, including MTP. Dense and mixed banks keep the usual admission checks in manifest order. The cache uses only the remaining budget and sampled headroom. The new mode requires an explicit cap and excludes `--paged-moe`, which also pages any bank above ID zero and any bank tagged for paged I/O.

## Modular Lake Targets

| Target | Default | Purpose |
| :--- | :---: | :--- |
| `LeanInfer` & `linfer` | **Yes** (`@[default_target]`) | Clean inference IR (`BlockGraph`), declarative model specs (`Qwen4`), static SRAM/VA-bank/`O_DIRECT` planner, plain Lean 4 contracts (`Spec.lean`), and `TRUSTED.md` linter (`0 import Lean`). |
| `LeanInferHexagon` | Opt-in | Qualcomm Hexagon CDSP (`v79` / `v81`) freestanding `hexagon-unknown-none-elf` `LLVMAst` emitter and admission gate. |
| `LeanInferCpu` | Opt-in | Executable ARM64 / host CPU reference kernels (RMSNorm, Walsh-Hadamard `FWHT`, quantized tile GEMM, DeltaNet, QSA) for differential validation. |
| `LeanInferMetal` | Opt-in | Apple Silicon Metal 3.0 backend plugin profile. |
| `LeanInferCuda` | Opt-in | NVIDIA target profile. Build the host with `-R -KlinferCuda=1` and the generated PTX include for hybrid inference. |
| `LeanInferProofs` | Opt-in | Pure-kernel soundness theorems (`0 sorryAx`), two-sided regression mutants, and `#verify_lean_infer_axioms_all`; `LeanInferAudit` audits every executable closure. |
| `LeanInferAudit` | Opt-in | Whole-tree axiom audit: one root per executable closure plus the backend libraries (`lake build LeanInferAudit`). |
| `LeanInferPacker` | Opt-in | Offline `BF16 + Hessian → .linfer` packer: safetensors / importance-matrix readers, Hessian-aware group-64 quantization, memory-bounded container emitter (`lake build LeanInferPacker`). |
| `LeanInferHost` | Opt-in | Host runtime: `O_DIRECT` Engram row reader and async prefetcher, linked to the `TRUSTED.md`-locked `c/linfer_host_shim.c` (`lake build LeanInferHost`). |

## License

MIT — see [`LICENSE`](LICENSE).
