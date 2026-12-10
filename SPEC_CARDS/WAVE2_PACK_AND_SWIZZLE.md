# Spec Card — Wave 2: `.linfer` v2 Container, HMX `4 x 32x32` Tile-Swizzle & Walsh-Hadamard Soundness

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 2 (Hardware-Native Pack Foundation + Rotated Bit-Plane Soundness)
- **Quorum Provenance**:
  - Wave 1 closeout quorum: see [`WAVE1_PLANNER_AND_FREESTANDING.md`](WAVE1_PLANNER_AND_FREESTANDING.md) (`Th0rgal/lean-infer#1`, merged `a01b6bf5450ca0478ebe98ddbab03244e27c493e`)
  - Wave 2 foundation commit: `a361d6b` (`.linfer` v2 codec + pure swizzle/FWHT models)
  - Wave 2 proof + audit commit: `9d7d138` on `feat/w2-spec` (kernel-checked swizzle/FWHT contracts)
  - Wave 2 packer commit: `a149229` on `feat/w2-spec` (offline `BF16 + Hessian -> .linfer` packer + CLI)
  - Wave 2 imatrix-format commit: `HEAD` of `feat/w2-spec` (both `llama.cpp` importance-matrix layouts: legacy `.dat` with trailer and GGUF `in_sum2` / `counts`, plus MoE block selection)
  - Wave 2 independent review: **missing (rate-limited)** — `12` read-only attempts on
    `anthropic/claude-fable-5-2` (mission `2106d87b-f6a0-4d14-93c3-025a2cdc317f` plus fresh consults
    `103f4882-8698-4e26-af17-0d52cbe28d56`, `e5be9c7a-48cb-4522-873c-6a9aef5728fe`,
    `7d3ee2ad-69c0-4f92-a2c3-15f51ed3a163`, `cb29dfb7-fbdf-41f6-9fd9-b39dca618e0e`,
    `e18442a8-3020-4fc7-a272-00d68ed1ec99`, `fce2a538-8d24-4d86-9b44-dd27831ecce8`) were all
    interrupted by model cooldown between `2026-12-09T10:04Z` and `12:52Z`; **no review findings were
    obtained** (latest cooldown expires `13:06:37Z`). The review remains outstanding and retryable; nothing in this card depends on an
    independent review having happened. See the mechanical self-check in section 2, which is
    explicitly *not* a substitute for it.
- **Covered Files**:
  - `LeanInfer/Pack/LinferFormat.lean` (`.linfer` v2: 64 B header, CRC-32 header/directory, 4096 B data offset alignment, 32 B bank records over `LeanInfer.Planner.VaBank`, 128 B tensor records, fail-closed target-profile validation)
  - `LeanInfer/Pack/SwizzleMath.lean` (`pow2`, `sumFin`, `HQ4`/`HQ2_HAD`/`HQ3_HAD` group-64 nibble & bit-plane codecs, `superTileRowDot` / `hmxSubtile32x32CroutonRow` / `hmxFourSubtileRowDot`, `multiSuperTileGemvRef` / `multiSuperTileGemvHmx`, exact integer `HVec` + `HVec.fwht`)
  - `LeanInfer/Spec.lean` (frozen; Wave 2 contracts `TileSwizzleEquiv`, `FwhtInvolution`, `FwhtInnerProductInvariant`)
  - `LeanInfer/Contracts/Wave2.lean` (new, default library: `StorageMapRoundTrip`, `TileStorageSwizzleEquiv`, `MultiSuperTileGemvEquiv`, `Hq4RoundTrip` / `Hq2RoundTrip` / `Hq3RoundTrip`, `FwhtSelfAdjoint`; Spec stays frozen)
  - `LeanInfer/Proofs/SwizzleProofs.lean` (kernel-checked proofs of the three Spec contracts)
  - `LeanInfer/Proofs/Wave2Proofs.lean` (proofs of every `Contracts.Wave2` contract plus four mutant refutations)
  - `LeanInfer/Proofs/AxiomAudit.lean` (hand-listed minimum + `#verify_lean_infer_axioms_all`, which enumerates every theorem under `LeanInfer.Proofs` from the environment)
  - `LeanInfer/Packer/Safetensors.lean` (fail-closed JSON + `safetensors` + `BF16`/`F16`/`F32`/`F64` decode + **both** `llama.cpp` importance-matrix layouts: legacy `.dat` with its `n_calls` + dataset-path trailer, and GGUF `general.type = "imatrix"` with `<name>.in_sum2` / `<name>.counts` F32 pairs split into one block per matrix)
  - `LeanInfer/Packer/Packer.lean` (Hessian-aware group-64 quantizer, rotated-domain dense refinement, `HQ_PAGE`/scalar payload packers, pack-plan parser, bank/layout planner, memory-bounded `.linfer` emitter)
  - `LeanInfer/Packer/PackCli.lean` (`linfer-pack selftest | pack | inspect | verify`)
  - `LeanInfer/Cpu/TileRef.lean` + `LeanInfer/Cpu/CpuTestCli.lean` (CPU reference gains the `HQ8` grid; `linfer-cpu-test` entry point moved out of `TileRef` so importer modules can own their own `main`)
  - `LeanInfer/Cpu/SwizzleParity.lean` (new: executable HMX `4 x 32x32` crouton schedule parity against the row-major reference, plus a negative control; `linfer-cpu-test` now runs `runCpuTileSelfTests` and `testSwizzleScheduleParity` before reporting PASS)
  - `lakefile.lean` (`LeanInfer.Pack` in the default library roots; opt-in `LeanInferPacker` lib and `linfer-pack` / `linfer-cpu-test` executables)

## 1. Plain-Lean Domain Requirements

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **Fail-closed `.linfer` v2 container** | `LeanInfer/Pack/LinferFormat.lean` | Every parsed artifact satisfies the magic/version/CRC/alignment invariants of the 64 B header, 32 B bank records and 128 B tensor records, and every tensor binding is validated against the `sm8750-hexagon-v79` target profile; malformed headers, directories, banks or tensors are rejected rather than repaired. |
| **HMX `2 x 2` (`4 x 32x32`) crouton schedule computes the row-major `64 x 64` super-tile dot product** | `TileSwizzleEquiv` (`LeanInfer/Spec.lean`) | For every row `r`, `hmxFourSubtileRowDot level scale x r = superTileRowDot level scale x r`: the depth-4 K-chunk accumulation (`8` chunks x `4` MACs per `32 x 32` crouton) plus the two column halves `qc = 0 / 1` and the row scale `scale[r]` (an exact `Int` in the model; binary16 on disk, see `TRUSTED.md`) equal the single `∑_{c < 64} level[r, c] * x[c]` sum, so the hardware tile order is a pure re-indexing of the reference GEMV. |
| **Unnormalized integer Fast Walsh-Hadamard Transform is an involution up to `2^k`** | `FwhtInvolution` (`LeanInfer/Spec.lean`) | `HVec.fwht (HVec.fwht v) = HVec.scale (pow2 k) v` for every `k` and every exact integer vector `v : HVec k`, i.e. the `H_{k+1} = [[H_k, H_k], [H_k, -H_k]]` butterfly tree is exactly invertible by the same transform scaled by `2^k` (no floating-point normalization in the kernel). |
| **Hadamard rotation preserves inner products up to `2^k`** | `FwhtInnerProductInvariant` (`LeanInfer/Spec.lean`) | `HVec.dot (HVec.fwht w) (HVec.fwht x) = pow2 k * HVec.dot w x`, so the `HQ2_HAD` / `HQ3_HAD` rotated-domain dot product equals the original-domain dot product after a total `1 / 2^k` normalization, i.e. `1 / √(2^k)` applied to each side (weights at pack time, activations at run time). The Float normalization itself is outside the model (`TRUSTED.md`). |
| **Super-tile storage order is a bijection and the HMX schedule reads it** | `StorageMapRoundTrip storageIdx`, `TileStorageSwizzleEquiv` (`LeanInfer/Contracts/Wave2.lean`) | Code `(r, c)` lives at storage index `64 r + c`; `storageRow` / `storageCol` invert it in both directions; `hmxStorageRowDot packed scale x r` (the schedule reading `packed (storageIdx r c)`) equals `scale r * ∑_c packed[64 r + c] * x[c]`. |
| **Multi-super-tile GEMV** | `MultiSuperTileGemvEquiv` (`LeanInfer/Contracts/Wave2.lean`) | For every `colTiles`, row block `rb` and row `r`, `multiSuperTileGemvHmx = multiSuperTileGemvRef`. |
| **Group-64 codec round trip** | `Hq4RoundTrip`, `Hq2RoundTrip`, `Hq3RoundTrip` (`LeanInfer/Contracts/Wave2.lean`) | `unpack (pack codes) i = codes i` for every group whose codes are `< 2^bits` (4, 2, 3). |
| **FWHT is self-adjoint** | `FwhtSelfAdjoint` (`LeanInfer/Contracts/Wave2.lean`) | `dot q (fwht x) = dot (fwht q) x` for every `k`. |

## 2. Epistemic Partition (Wave 2 Gate — every `LeanInfer.Proofs` theorem audited)

- **Proved (`kernel-checked`, `0 sorryAx`, `0 native_decide`, audited by `#verify_lean_infer_axioms_wave2`)**:
  - Index/summation infrastructure: `sumFin_congr`, `sumFin_add`, `sumFin_grid`, `sumFin_mul` (`LeanInfer/Proofs/SwizzleProofs.lean`)
  - Tile swizzle: `chunk32_eq_fin`, `hmxSubtile32x32CroutonRow_eq`, `hmxFourSubtileRowDot_eq_superTileRowDot`, `tileSwizzleEquiv_holds`
  - Walsh-Hadamard: `fwht_add`, `fwht_sub`, `fwht_scale`, `fwht_fwht`, `fwhtInvolution_holds`, `hvec_dot_butterfly`, `fwht_dot`, `fwhtInnerProductInvariant_holds`
  - Wave 2 contract extensions (`LeanInfer/Proofs/Wave2Proofs.lean`): `storageIdx_roundTrip`, `tileStorageSwizzleEquiv_holds`, `multiSuperTileGemvEquiv_holds`, `hq4_roundTrip`, `hq2_roundTrip`, `hq3_roundTrip`, `fwht_dot_comm`, `fwht_selfAdjoint`
  - Mutant refutations (two-sided: each contract is parameterised by the implementation, so a mutant is refuted against the same statement): `colMajorStorageMutant_not_roundTrip`, `hq4SwappedMutant_not_roundTrip`, `hq3DroppedPlaneMutant_not_roundTrip`, `lowerButterflyMutant_not_selfAdjoint`; `oneHot_roundTrips` shows the witnesses are accepted by the real codecs
  - Axiom gate: the hand lists (`23` Wave 1 + `28` Wave 2) are a required minimum; `#verify_lean_infer_axioms_all` enumerates **all `120`** theorems under `LeanInfer.Proofs` from the environment, so a new theorem cannot escape the audit. All depend only on `[propext, Classical.choice, Quot.sound]`
- **Tested (`lake build` of all eleven targets)**:
  - `LeanInfer`, `linfer`, `LeanInferHexagon`, `LeanInferCpu`, `LeanInferMetal`, `LeanInferCuda`, `LeanInferProofs`, `LeanInferPacker`, `linfer-hexagon-emit`, `linfer-cpu-test`, `linfer-pack` — `135` jobs, `0` warnings, `0` errors
  - `linfer lint` PASS (`TRUSTED.md` line+FNV-1a-64 locked, `0` forbidden axioms/FFI, Core layering clean)
  - `linfer-cpu-test` PASS (`67` ok-checks: FWHT involution/rejection, FP16 scale codec, super-tile geometry, `HQ4`/`HQ3_HAD`/`HQ2_HAD` byte-exactness + cosine floors, `HQ_PAGE` CRC/slot/row checks, and the `10` HMX crouton schedule-parity checks below)
  - Executable CPU counterpart of the proven `LeanInfer.Spec.TileSwizzleEquiv`
    (`LeanInfer/Cpu/SwizzleParity.lean`, `linfer-cpu-test`): `multiSuperTileGemvHmx` equals
    `multiSuperTileGemvRef` for **all 64 rows** of five `(colTiles, rowTile)` shapes
    (`(1,0)`, `(2,0)`, `(2,1)`, `(3,2)`, `(4,1)`), for a full `128 x 192` GEMV
    (`2` row tiles x `3` column tiles, `0/128` outputs differ), and for codes **decoded from real
    packed `HQ4` bit-plane bytes** (`0/64` rows differ); every case reports `max|Δ| = 0`
  - The same module carries a **negative control** so the parity check cannot pass vacuously: a
    deliberately wrong schedule (vertical sub-tile half swapped) differs from the row-major reference
    on `64/64` rows, and the decoded-code input is asserted to span the signed grid (`codes in [0, 15]`)
  - Scope: this is exact **integer schedule parity on the CPU reference**, not the deferred one-layer
    `>= 0.9995` float cosine gate (no `hexagon-sim`, no real Qwen4 weights)
  - `linfer-pack selftest` PASS (`66` ok-checks, including the `hc_down_inject [8192, 260]` true-shape / zero-padded super-tile case: `safetensors` round trips and fail-closed rejections, legacy importance-matrix normalization by `ncall` plus all three trailer variants (with `n_calls`, dataset path only, absent) and trailing-byte / truncation / `ncall = 0` handling, GGUF importance-matrix normalization by `counts`, merged-MoE block splitting, GGUF rejection of truncation / missing `.counts` / non-`imatrix` `general.type` / unsupported version / non-F32 `in_sum2` / unknown metadata value type, rotated-Hessian closed form vs brute-force `R diag(h) R`, weighted-vs-unweighted equivalence for `HQ4`/`HQ8`/`HQ3_HAD`, layout planning + full `.linfer` emission re-validated by the frozen decoder, payload CRC-32s, dequantized `HQ4` cosine)
  - `linfer-pack pack` reports the detected importance-matrix layout (`gguf` / `legacy`) and entry count; legacy files written before the trailer existed still pack (backward-compatible exact consumption)
  - **Real-artifact compatibility (fixes a reader bug found by reading real bytes)**: `llama.cpp`
    allocates `in_sum2` as `[cols, nmat]` and `counts` as `[1, nmat]`, but the GGUF writer stores
    `ggml_n_dims` dimensions and so **drops trailing singleton dimensions**: a dense weight
    (`nmat = 1`) is on disk as `[cols]` / `[1]`, a merged MoE weight stays `[cols, nmat]` / `[1, nmat]`.
    Recent writers also add `imatrix.stats_schema` (12 strings), an optional `imatrix.n_layer_nextn`,
    and the per-weight tensors `.in_sum` / `.stats`. The reader previously required 2-D dims and would
    have rejected every dense weight of every real file; it now accepts the collapsed and uncollapsed
    forms (`imatrixDims?` in `LeanInfer/Packer/Safetensors.lean`), also accepts a flat `[cols * nmat]` /
    `[nmat]` form (not produced by real writers for `nmat > 1`, same payload), and still rejects every
    other combination (`nval` not a multiple of `nmat`, 3-D dims, transposed `counts`, `nmat` mismatch)
  - Real bytes read (privileged read-only `head -c` on `dgx-spark`, `ops_read` grant
    `7421a581-51bf-43c6-8b65-222380c8ef1d`): `qwen3asr.imatrix.text-bilingual.gguf` and
    `qwen3asr.imatrix.audio+text-bilingual.gguf` headers decode as GGUF **v3**, `tensor_count = 784`,
    `kv_count = 5`, `general.type` = string `"imatrix"`, `imatrix.datasets` = array-of-string
    (`["corpus/calib_bilingual.txt"]`), `imatrix.chunk_count` = **u32 `38`**, `imatrix.chunk_size` =
    **u32 `4096`**, `imatrix.stats_schema` = array-of-string with 12 entries (`sum_sq`, `mean`,
    `elements`, `std_deviation`, `skewness`, `kurtosis`, `gain`, `h_norm`, `l2_dist`, `cossim`,
    `pearson`, `covariance`); first weight `blk.0.attn_k.weight` carries four 1-D F32 tensors —
    `in_sum2` dims `[2048]` offset `0`, `counts` dims `[1]` offset `8192`, `in_sum` dims `[2048]`
    offset `8224`, `stats` dims `[12]`. Every one of these matches what the reader now accepts
  - Synthetic coverage for the real shape: the test builder's `ggmlNDims` mode emulates the writer
    (dense `[cols]` / `[1]`, MoE `[cols, nmat]` / `[1, nmat]`, `.in_sum` same shape, `.stats` `[12]`,
    6 KVs including `imatrix.n_layer_nextn`) and parses, normalizes by `counts` and splits MoE blocks;
    the flat form and mixed forms are accepted; four fail-closed rejections
  - End-to-end CLI evidence on a synthetic `BF16` artifact (`4` tensors, `1` bank, `36 864 B`, payload CRC-32s verified by `linfer-pack inspect`): `HQ4` `cos = 0.995854`, `HQ3_HAD` (`hadBlock = 128`) `cos = 0.984239`, `HQ8` `cos = 0.999984`, `HQ_PAGE` `cos = 0.995807`; `linfer-pack verify ... 0.9` PASS, `... 0.99` FAIL (floor enforced, exit `1`), unparseable floor fails closed
  - End-to-end CLI evidence with a GGUF importance matrix (`4` tensors, `1` bank, `36 864 B`): `pack` + `verify ... 0.9` PASS (`HQ4` `cos = 0.995832`, `HQ3_HAD` `cos = 0.984239`, `HQ8` `cos = 0.999984`, `HQ_PAGE` `cos = 0.995807`); a merged two-block (MoE) entry packs with `"expert": 1` and fails closed both without `expert` and with an out-of-range `expert`
- **Implemented but not kernel-checked (packer pipeline — executed evidence only)**:
  - Weighted/rotated quantization quality, layout planning, and container emission are executable code validated by the tests above; they carry no proof obligation and no accuracy claim beyond the measured cosines
  - `HQ8` (`TileFmt.hq8`, `QuantFormat.hq8Tile`) is a reference/packer format only: the Wave 2 proofs cover the swizzle and FWHT contracts, which are bit-width independent, but no `HQ8`-specific theorem is claimed
- **Unchecked (TCB — line + FNV-1a-64 locked in [`TRUSTED.md`](../TRUSTED.md))**:
  - Lean 4.36 kernel, `lean-sys`, `lean-native` `LLVMAst`, `c/linfer_abi.h` 8-kernel C ABI header, `clang` / `hexagon-clang`, Linux `O_DIRECT` + QuRT FastRPC drivers.
  - Model gap (`TRUSTED.md`, "Unchecked model gap (Wave 2)"): the Float FWHT reference and its `1 / √(2^k)` normalization, binary16 row scales, the `TileRef` byte codec vs. the pure codecs (tested, not proved), and the not-yet-written Hexagon C leaf kernels.
- **Self-checked only (mechanical, performed because the independent review could not run)**:
  - No `sorry`, `admit`, `native_decide`, `trustCompiler`, `unsafe` or `partial` occurs in
    `LeanInfer/Proofs/SwizzleProofs.lean`, `LeanInfer/Spec.lean`, `LeanInfer/Pack/SwizzleMath.lean` or
    `LeanInfer/Proofs/AxiomAudit.lean` (only doc-comment mentions of `0 sorryAx` / `0 native_decide`)
  - `tileSwizzleEquiv_holds`, `fwhtInvolution_holds` and `fwhtInnerProductInvariant_holds`
    (`SwizzleProofs.lean:570`, `:576`, `:580`) conclude the exact `LeanInfer.Spec` propositions
    `TileSwizzleEquiv level scale x r` (arbitrary `r : Fin 64`), `FwhtInvolution k v` and
    `FwhtInnerProductInvariant k w x`, i.e. they are instantiations and not reformulations
  - This is a text/structure check by the author, not an independent audit: contract vacuity,
    spec-card overstatement and trivial-theorem risk remain unreviewed
- **Deferred (still open in Wave 2, not claimed by this card)**:
  - Independent read-only milestone review of the proof/format foundation (`SwizzleProofs.lean`,
    `Spec.lean`, `SwizzleMath.lean`, `AxiomAudit.lean`, this card): rate-limited, `12` attempts, `0`
    findings obtained; still outstanding and retryable
  - `Qwen4` plugin extension for the pack pipeline (source-tensor name mapping + per-layer format policy; the packer is currently driven by an explicit plan file)
  - One-layer `hexagon-sim` / CPU / BF16 cosine-similarity `>= 0.9995` parity harness (the CPU-side
    *integer schedule* parity is now executable and passing — see section 2 — but the float one-layer
    cosine gate still needs `hexagon-sim` and real Qwen4 weights)
  - WikiText-2 perplexity `< 5.25` measurement
  - End-to-end parse of a real `llama.cpp` `imatrix` artifact: the **header, metadata and tensor-info
    conventions are now verified against real bytes** (see section 2), and the reader accepts the
    collapsed and uncollapsed shapes, but the artifact payload could not be transferred off `dgx-spark` (privileged
    output rejects non-UTF-8, `od`/`strings`/`base64`/`llama-gguf` are outside the `ops_read` allowlist,
    and `head -c` can only return the longest valid-UTF-8 prefix), so **decoded importance values from a
    real file are still unverified** — only synthetic legacy/GGUF files have been parsed end to end.
    No Qwen4 importance matrix is reachable either
  - Production calibration of the `HQ2_HAD` + `HQ_PAGE` quantizer on real weights (only synthetic artifacts have been packed)
  - Blocking inputs: no Qwen4 BF16 / Hessian / Engram source artifacts (checked `dgx-spark` read-only: GGUF/NVFP4 caches plus Qwen3-ASR and Voxtral imatrices; `/mnt/spark-vault` is root-only) and no `hexagon-sim` in the current environment (`qemu-hexagon` and `clang-18 --target=hexagon-unknown-none-elf` are available as a functional substitute only, never as a silent gate replacement)

## 3. Pack Plan Contract (`linfer-pack pack`)

```
linfer-pack pack <plan.json> <model.safetensors> <imatrix|-> <out.linfer>
linfer-pack verify <plan.json> <model.safetensors> <file.linfer> [minCos]
```

```json
{"tensors":[{"src":"blk.0.attn_q.weight","name":"blk.0.attn_q.weight","layer":0,
             "fmt":"hq4Tile","rows":64,"cols":64,"hadBlock":0}]}
```

- `fmt` accepts exactly `hq2Had`, `hq3Had`, `hq4Tile`, `hq8Tile`, `hqPage4K`, `bf16`, `f32`; anything else is rejected.
- `hadBlock` defaults to `0` and must be an explicit power of two for the rotated formats (`hq2Had`, `hq3Had`).
- `src` / `name` must be unique, shapes must match the source tensor, tile formats must be super-tiled (`rows % 64 = 0`, `cols % 64 = 0`), `hqPage4K` requires `cols = 128`, and every tensor binding is re-checked against the `sm8750-hexagon-v79` target profile during layout planning.
- `expert` is optional and selects one importance-matrix block for merged 3-D (MoE) source tensors whose GGUF `imatrix` entry carries one block per expert; a multi-block entry without `expert` (or with an out-of-range `expert`) is rejected.
- Without an importance matrix (`-`) the packer uses uniform weights; with one, per-column weights are broadcast per row and only affect the unrotated search (rotated formats use the constant-diagonal dense refinement). A block whose call count is zero (never activated) is treated as uniform weights, matching the missing-entry fallback.
