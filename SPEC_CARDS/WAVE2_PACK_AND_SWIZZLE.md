# Spec Card — Wave 2: `.linfer` v2 Container, HMX `4 x 32x32` Tile-Swizzle & Walsh-Hadamard Soundness

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 2 (Hardware-Native Pack Foundation + Rotated Bit-Plane Soundness)
- **Quorum Provenance**:
  - Wave 1 closeout quorum: see [`WAVE1_PLANNER_AND_FREESTANDING.md`](WAVE1_PLANNER_AND_FREESTANDING.md) (`Th0rgal/lean-infer#1`, merged `a01b6bf5450ca0478ebe98ddbab03244e27c493e`)
  - Wave 2 foundation commit: `a361d6b` (`.linfer` v2 codec + pure swizzle/FWHT models)
  - Wave 2 proof + audit commit: `HEAD` of `feat/w2-spec` (this card)
  - Wave 2 independent review: pending one read-only Genius milestone review
- **Covered Files**:
  - `LeanInfer/Pack/LinferFormat.lean` (`.linfer` v2: 64 B header, CRC-32 header/directory, 4096 B data offset alignment, 32 B bank records over `LeanInfer.Planner.VaBank`, 128 B tensor records, fail-closed target-profile validation)
  - `LeanInfer/Pack/SwizzleMath.lean` (`pow2`, `sumFin`, `HQ4`/`HQ2_HAD`/`HQ3_HAD` group-64 nibble & bit-plane codecs, `superTileRowDot` / `hmxSubtile32x32CroutonRow` / `hmxFourSubtileRowDot`, `multiSuperTileGemvRef` / `multiSuperTileGemvHmx`, exact integer `HVec` + `HVec.fwht`)
  - `LeanInfer/Spec.lean` (Wave 2 contracts `TileSwizzleEquiv`, `FwhtInvolution`, `FwhtInnerProductInvariant`)
  - `LeanInfer/Proofs/SwizzleProofs.lean` (kernel-checked proofs of the three contracts)
  - `LeanInfer/Proofs/AxiomAudit.lean` (`wave2PureKernelTheorems` + `#verify_lean_infer_axioms_wave2`)
  - `lakefile.lean` (`LeanInfer.Pack` added to the default library roots)

## 1. Plain-Lean Domain Requirements

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **Fail-closed `.linfer` v2 container** | `LeanInfer/Pack/LinferFormat.lean` | Every parsed artifact satisfies the magic/version/CRC/alignment invariants of the 64 B header, 32 B bank records and 128 B tensor records, and every tensor binding is validated against the `sm8750-hexagon-v79` target profile; malformed headers, directories, banks or tensors are rejected rather than repaired. |
| **HMX `2 x 2` (`4 x 32x32`) crouton schedule computes the row-major `64 x 64` super-tile dot product** | `TileSwizzleEquiv` (`LeanInfer/Spec.lean`) | For every row `r`, `hmxFourSubtileRowDot level scale x r = superTileRowDot level scale x r`: the depth-4 K-chunk accumulation (`8` chunks x `4` MACs per `32 x 32` crouton) plus the two column halves `qc = 0 / 1` and the inline row scale `scale[r]` equal the single `∑_{c < 64} level[r, c] * x[c]` sum, so the hardware tile order is a pure re-indexing of the reference GEMV. |
| **Unnormalized integer Fast Walsh-Hadamard Transform is an involution up to `2^k`** | `FwhtInvolution` (`LeanInfer/Spec.lean`) | `HVec.fwht (HVec.fwht v) = HVec.scale (pow2 k) v` for every `k` and every exact integer vector `v : HVec k`, i.e. the `H_{k+1} = [[H_k, H_k], [H_k, -H_k]]` butterfly tree is exactly invertible by the same transform scaled by `2^k` (no floating-point normalization in the kernel). |
| **Hadamard rotation preserves inner products up to `2^k`** | `FwhtInnerProductInvariant` (`LeanInfer/Spec.lean`) | `HVec.dot (HVec.fwht w) (HVec.fwht x) = pow2 k * HVec.dot w x`, so the `HQ2_HAD` / `HQ3_HAD` rotated-domain dot product equals the original-domain dot product after the single `1 / 2^k` normalization applied at pack time and at activation time. |

## 2. Epistemic Partition (Wave 2 Gate — 16 Audited Pure-Kernel Theorems)

- **Proved (`kernel-checked`, `0 sorryAx`, `0 native_decide`, audited by `#verify_lean_infer_axioms_wave2`)**:
  - Index/summation infrastructure: `sumFin_congr`, `sumFin_add`, `sumFin_grid`, `sumFin_mul` (`LeanInfer/Proofs/SwizzleProofs.lean`)
  - Tile swizzle: `chunk32_eq_fin`, `hmxSubtile32x32CroutonRow_eq`, `hmxFourSubtileRowDot_eq_superTileRowDot`, `tileSwizzleEquiv_holds`
  - Walsh-Hadamard: `fwht_add`, `fwht_sub`, `fwht_scale`, `fwht_fwht`, `fwhtInvolution_holds`, `hvec_dot_butterfly`, `fwht_dot`, `fwhtInnerProductInvariant_holds`
  - Wave 1 gate is unchanged and still enforced in the same compile: `23` Wave 1 + `16` Wave 2 pure-kernel theorems, all depending only on `[propext, Classical.choice, Quot.sound]`
- **Tested (`lake build` of all nine targets)**:
  - `LeanInfer`, `linfer`, `LeanInferHexagon`, `LeanInferCpu`, `LeanInferMetal`, `LeanInferCuda`, `LeanInferProofs`, `linfer-hexagon-emit`, `linfer-cpu-test` — `112` jobs, `0` warnings, `0` errors
- **Unchecked (TCB — line + FNV-1a-64 locked in [`TRUSTED.md`](../TRUSTED.md))**:
  - Lean 4.36 kernel, `lean-sys`, `lean-native` `LLVMAst`, `c/linfer_abi.h` 8-kernel C ABI header, `clang` / `hexagon-clang`, Linux `O_DIRECT` + QuRT FastRPC drivers.
- **Deferred (still open in Wave 2, not claimed by this card)**:
  - Offline `BF16 + Hessian -> .linfer` packer CLI and the `HQ2_HAD` + `HQ_PAGE` production quantizer
  - `Qwen4` plugin extension for the pack pipeline
  - One-layer `hexagon-sim` / CPU / BF16 cosine-similarity `>= 0.9995` parity harness
  - WikiText-2 perplexity `< 5.25` measurement
  - Blocking inputs: no local BF16/Hessian source artifacts and no `hexagon-sim` in the current environment (`qemu-hexagon` and `clang-18 --target=hexagon-unknown-none-elf` are available as a functional substitute only, never as a silent gate replacement)
