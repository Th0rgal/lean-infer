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
- **Not tested:** On-device QuRT user-DMA cycle timing and HMX crouton execution (the leaf kernels are
  implemented and verified on device from Wave 3 onward).

## Hexagon v79 CDSP FastRPC Skeleton

`c/linfer_cdsp_skel.c`, 326 lines, fnv1a64=0xa9814ca1ca5de10a
`c/hexagon_skel.lds`, 25 lines, fnv1a64=0x91fb632686a07ea4

- **Does:** Freestanding Hexagon v79 (`hexagon-unknown-none-elf`, `-mcpu=hexagonv79 -mhvx -mhvx-length=128b`)
  FastRPC unsigned-PD skeleton linked directly with the Lean-emitted `moe.o`, `deltanet.o`, and `qsa.o`
  object files using `c/hexagon_skel.lds` (classic 3-PHDR `PT_LOAD`/`PT_DYNAMIC` QuRT ELF layout, zero
  Qualcomm Hexagon SDK headers or libraries). Exposes `linfer_cdsp_skel_handle_invoke` with Method 0
  (8 MB VTCM probe + HVX unit count + live invocation of the Lean-emitted MoE/DeltaNet/QSA graphs) and
  Method 1 (bounds-checked `HQ8`/`HQ4`/`HQ3_HAD`/`HQ2_HAD` super-tile GEMV + `FWHT_64` in 8 MB VTCM,
   inner group-64 dot on HVX 128 B; `x` quantized once per column tile into a 128 B `xb`
   with even lanes, odd lanes, then 64 zero bytes)
  and Method 2 (persistent `rpcmem` doorbell poll; 8 MB VTCM acquired for the whole loop).
- **Trusted:** Weak QuRT/HAP symbols (`HAP_request_VTCM`, `HAP_release_VTCM`, `qurt_hvx_get_units`,
  `qurt_hvx_lock`, `qurt_hvx_unlock`, `qurt_sysclock_get_hw_ticks`) resolved at load time by
  `/vendor/dsp/cdsp/fastrpc_shell_unsigned_3`, bounds checks on FastRPC `remote_arg` buffers, the
   HVX 128 B group-64 dot (HQ4: `vlsrw` by 4 and `& 0x0F` split nibbles, then
   `vrmpybusv` of low nibbles against even `x_q` lanes and high nibbles against odd lanes
   (`vror` by 96 B); bit-plane codes in a 128 B `idx` fed straight to `vrmpy`; words reduced by
   a `vror`+`vaddw` tree of `32, 16, 8, 4` bytes and one `V6_extractw_128B` at offset `0`;
   executed only when both
   `qurt_hvx_lock` and `qurt_hvx_unlock` resolve and `qurt_hvx_lock(1)` (`QURT_HVX_MODE_128B`) returns
   `0`), the 64 B `DoorbellState` (56 B payload + `pad[2]`), and the Method 2 offset checks plus
   `__ATOMIC_RELEASE` stores of `done_seq` on every exit path. Method 2 reads `fmt`/`rows`/`cols`/
   `had_block`/`w_off`/`x_off`/`y_off` once, accepts only `cmd == 1` (GEMV) and `cmd == 0xFFFFFFFF`
   (shutdown, else `-11`), starts from the current `seq`, and expects uncached `rpcmem`
   (`RPCMEM_FLAG_UNCACHED`). `xb` is used for HVX only when `vtcm` is 128 B aligned.
- **Tested:** Compiled with LLVM 23.1.7 (`-Wall -Wextra -Werror`) and executed live on a folded
  Motorola Razr 60 Ultra (`SM8750` Hexagon v79 CDSP, 6 × 128 B HVX, 8 MB VTCM) on real
  `Qwen/Qwen4-35B-A3B` Layer-0 BF16 weights (`HQ8` cosine `0.999929`, `HQ4` `0.990977`, `HQ3_HAD`
  `0.985138`, `HQ2_HAD` `0.944241`; `0 adsp_ssr`, `0 lmkd`).
- **Not tested:** On-device HVX throughput (the host cross-check is `tools/hvx_gemv_check.c`, cosine
  `>= 0.9999` against the scalar FP32 group dot) and full 40-layer decode/prefill gates.

## Host O_DIRECT shim

`c/linfer_host_shim.c`, 204 lines, fnv1a64=0x21c4faf02f466dd2
`LeanInfer/Host/OdirectFfi.lean`, 52 lines, fnv1a64=0xb4320d38e45105ce

- **Does:** Ten Lean FFI exports (`linfer_odirect_open`, `linfer_odirect_open_rw`,
  `linfer_odirect_size`, `linfer_odirect_pread`, `linfer_odirect_pwrite`, `linfer_odirect_close`,
  `linfer_cdsp_open`, `linfer_cdsp_probe`, `linfer_cdsp_gemv`, `linfer_cdsp_close`)
  bound by `LeanInfer/Host/OdirectFfi.lean`, the only module allowed to declare `@[extern]`.
  `linfer lint` checks that the bound symbols equal the shim's `LEAN_EXPORT` symbols, that every
  `extern` token there is an `@[extern "sym"]` attribute, and that each export takes as many C
  parameters as its Lean binding has binders (no `IO` world argument). Those structural checks read
  raw source and are not a parser, so the binding module itself is also line- and FNV-locked here
  (lint fails if it is not listed): any edit to it, including comments, needs a `TRUSTED.md` update.
  Paths containing a NUL byte are rejected; `off_t` is 64-bit.
  Built with `-Wall -Wextra -Werror` into `liblinfer_host_shim.a`.
- **Trusted:** Read-only files are opened `O_RDONLY | O_DIRECT | O_CLOEXEC`. Prefix-cache files are
  opened `O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC` with mode `0600` (`linfer_odirect_open_rw`; empty
  paths rejected). The open fails where `O_DIRECT` is unavailable, never silently falling back to
  buffered I/O. `pread` returns a `ByteArray` of exactly `len` bytes or an IO error: it rejects
  offsets or lengths that are not multiples of 4096, `len = 0`, `len > 1 MiB` and offset overflow,
  retries `EINTR`, fails on EOF, and reads through a 4096-aligned `posix_memalign` bounce buffer
  (the `O_DIRECT` user-buffer rule). `pwrite` (`linfer_odirect_pwrite`) writes exactly `data.size`
  bytes at `offset` or an IO error: it rejects a non-`ByteArray`, offsets or lengths that are not
  multiples of 4096, `len = 0` and offset overflow (`offset > INT64_MAX - len`), copies into a
  4096-aligned bounce buffer, retries `EINTR`, and loops until every byte is written (a zero-length
  `pwrite` is an error). No `FILE*`, so a read is never followed by a write on one stdio stream.
  The FastRPC exports `dlopen("libcdsprpc.so", RTLD_NOW)` by bare name (not a `/vendor/lib64` path)
  and resolve `remote_session_control`, `remote_handle64_open`, `remote_handle64_invoke`, and
  `remote_handle64_close` once into static globals. `linfer_cdsp_open` rejects an empty URI and a
  URI containing a NUL byte, then calls `remote_session_control(2, &(struct {int d; int e;}){3, 1}, 8)`
  (unsigned PD, CDSP domain 3) and `remote_handle64_open`. `linfer_cdsp_probe` invokes Method 0
  (`sc = (0u << 24) | (0u << 16) | (1u << 8)`, `n_in = 0`, `n_out = 1`) into a 32-byte `uint32_t out[8]`
  and returns those little-endian words (`magic, arch, hvx_units, vtcm_ok, dma_calls, hmx_calls,
  hvx_calls, rc_sum`). `linfer_cdsp_gemv` requires both inputs to be `ByteArray`s and
  `0 < rows ≤ 65536` with `rows` a multiple of 64, allocates `rows * 4` bytes (checked in
  `uint64_t`), and invokes Method 1 (`sc = (1u << 24) | (3u << 16) | (2u << 8)`, `pra[0..2]` in,
  `pra[3..4]` out). A missing library or a non-zero FastRPC `rc` is `IO.userError`, never a crash.
- **Tested:** `linfer-host-test` (synthetic 3-page shard: every row read back exactly, parallel and
  async prefetch, misaligned / zero / oversized / past-EOF / straddling-EOF reads, out-of-range rows
  and heads, short and missing files all rejected; prefix-cache create/write/read through
  `O_DIRECT`, plus `odirectPwrite` rejecting offset `4095` and length `100`; `openCdsp ""` rejected
  and `openCdsp "file:///..."` a clean error where `libcdsprpc.so` is absent).
- **Not tested:** UFS 4.0 latency and the 0 MB page-cache growth gate on the Razr (Wave 3 device gate).
  On-device FastRPC open, Method 0, and Method 1 (this host has no `libcdsprpc.so`).

## Axiom-audit modules

`LeanInfer/Proofs/AuditCore.lean`, 54 lines, fnv1a64=0x4219d8bc047d92b5
`LeanInfer/Proofs/AxiomAudit.lean`, 136 lines, fnv1a64=0x6622f47d8366a035

- **Does:** Define the `#verify_lean_infer_axioms*` commands (`Lean.collectAxioms` over every
  `LeanInfer.*` constant) and the hand-listed theorem audit.
- **Trusted:** They are the only modules allowed to `import Lean` or define `elab` commands, so they
  run arbitrary code at elaboration time; they are line- and FNV-locked here (lint fails if either is
  unlisted or stale). Every other Lean file is banned from elaboration-time code execution:
  `run_cmd`, `run_elab`, `run_meta`, `by_elab`, `elab`, `elab_rules`, `macro`, `macro_rules`,
  `syntax`, `initialize`, `builtin_initialize`, user simprocs, `runParserCategory`, `evalExpr`,
  `evalConst`, `addDecl`, `addAndCompile`.

## Axiom-audit scope

Every `LeanInfer.*` module is audited for non-standard axioms by `Lean.collectAxioms` at build time:
`LeanInferProofs.lean` (`#verify_lean_infer_axioms_all`, proof modules and their imports) plus the
four `LeanInferAudit` roots `LeanInfer/Audit/{Driver,Cpu,Hexagon,Packer}.lean`
(`#verify_lean_infer_axioms_closure`, one per executable closure, since each `lean_exe` root defines
`main`). `linfer lint` fails if any `LeanInfer.*` module lies outside the import closure of these
roots, if a root does not run its audit command, or if any source contains the tokens `native`
(`decide +native`, `native := true`), `bv_decide` or `skipKernelTC`, regardless of spacing or `«»`
quoting. Lean core, `lean-sys` and `lean-native` are outside the audit.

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
- **CPU codec vs. pure codec.** `TileRef.packGroup64` / `unpackGroup64` are intended to equal
  `packHq{2,3,4}Group64` / `unpackHq{2,3,4}Group64`; this is checked by the executable differential
  `LeanInfer.Cpu.testCodecDifferential` in `linfer-cpu-test` (258 groups per format, pack byte
  equality and both cross-unpack directions, plus a swapped-nibble negative control), not by a refinement
  proof. `TileRef.groupPlaneOffset` placing group `r` at `r * groupBytes` is the byte-level form of
  `storageIdx` (row-major by group); that correspondence is by inspection only.
- **Code-to-level map.** The contracts take integer levels. `TileRef.QuantGrid.level` maps a code `u`
  to `u + offset` in `Float`: `HQ4` `[-8, 7]`, `HQ8` `[-128, 127]`, `HQ3_HAD` `[-4, 3]` are integers,
  but `HQ2_HAD` uses the half-integer grid `{±0.5, ±1.5}` (offset `-1.5`). The integer model covers
  `HQ2_HAD` only after scaling levels by `2` (absorbed into the row scale); this map is not modeled.
- **Container validator.** `LinferFormat.checkLinferManifestBool` is proved to decide
  `LinferManifestSound` exactly (`linferValidatorExact_holds`). The byte-level decoder
  (`decodeAndValidateLinferDirectory?`) that produces the manifest is not modeled; it is exercised by
  the `linfer-pack selftest` positive and negative container checks.
- **Hexagon C leaf kernels.** `linfer_hmx_gemm_qtile` and the other 7 leaf kernels exist only as
  prototypes in `c/linfer_abi.h`. When implemented they are trusted C code, related to
  `hmxStorageRowDot` (`hmxStorageRowDot_eq_ref`) / `multiSuperTileGemvHmx` by the one-layer parity gate (cosine `>= 0.9995`)
  only; that gate and the WikiText-2 perplexity gate (`< 5.25`) are deferred to Wave 3 (the Qwen4
  weights on `dgx-spark` are root-only; operator decision 10 Dec).
