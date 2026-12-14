# Training-only Qwen4 importance capture

`scripts/quality_calibrate.py` prepares a legacy importance matrix for
`linfer-pack`. Keep the output and all model-selection decisions separate
from the held-out quality run. The command accepts no token file, route
trace, evaluation text or arbitrary split name.

Use the local checkpoint and isolated environment in [BF16_STREAM.md](BF16_STREAM.md).
Provide the raw WikiText-2 ZIP and the pinned lm-evaluation-harness
preprocessor from [QUALITY.md](QUALITY.md). The script opens only the training
member. It verifies the raw member and the preprocessor before executing
the latter, then verifies the detokenized text and exact ID prefix.

```sh
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python3 -B tests/quality_calibrate_test.py
python3 -B scripts/quality_calibrate.py "$CHECKPOINT" "$WIKI_ZIP" "$PREPROCESSOR" train-calibration
```

For GPU offload use `--device cuda:0 --cuda-budget-mib "$ALLOCATED_MIB"`.
The same allocator and external resource caveats apply as for the BF16
reference. Shard verification reads the full snapshot. Keep the model
directory immutable during capture. Use only a finished `imatrix.dat`
whose SHA-256 matches `calibration.json`. A partial file indicates an
interrupted run.

## Sampling

| Stage | SHA-256 |
| --- | --- |
| `wikitext-2-raw/wiki.train.raw` | `6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57` |
| Detokenized UTF-8 bytes | `5312e9e1271c287132d8f2efa889b5be227729821beb82758f8fb8709367afe7` |
| First 4,096 IDs as little-endian uint32 | `46c783a4cae3a6955b2fe8b89058c0e9c87e7c195da9cc1056d1efc99f4a2179` |

Tokenize the first 65,536 Unicode characters with the pinned tokenizer and
`add_special_tokens=False`. Use all 512 inputs in each of eight contiguous
independent windows. Each window starts at position zero without cache.
This small fixed training prefix is a reproducible pilot. Rare experts and
other domains may need additional **training** samples. Reserve validation
for comparing quantization candidates and test for the frozen final report.

## Mapping to the packer

Pre-hooks observe decoder and final mixer linear inputs, including the
router. The final mixer output supplies the input to `lm_head.weight`.
The capture omits the costly vocabulary projection. For each token, each
selected expert receives one unweighted observation of the input to its
combined gate/up matrix. `expert_counts[layer][expert]` counts selections.
The total per full layer must equal 4,096 × 8. Routing weights are applied
after the expert output in this architecture.

Each legacy entry stores its token count and one FP32 sum of squares per
input column, accumulated in CPU FP64. The original, pre-Hadamard basis
matches [Packer.lean](../LeanInfer/Packer/Packer.lean). The
[legacy reader](../LeanInfer/Packer/Safetensors.lean) divides by the
count and uses uniform importance for zero-count experts.

- Dense plan `src` keys match the safetensors names, for example
  `model.language_model.layers.0.linear_attn.in_proj_qkv.weight`.
- For expert `e`, export the contiguous 2-D slice
  `model.language_model.layers.L.mlp.experts.gate_up_proj[e, :, :]`
  as `model.language_model.layers.L.mlp.experts.e.gate_up_proj`, replacing
  both `L` and `e` with decimal indices. Use that exact `src` without
  the plan's `expert` field. Each legacy entry has one block. The current
  CLI expects a 2-D source and cannot directly pack a merged 3-D tensor.
- Apply the same slicing rule to `down_proj`. Its input is the elementwise
  product of the activated gate and the up branch. A pre-hook replays only
  those two projections for the selected rows in eager order. This adds
  calibration work. It leaves the reference forward path unchanged.
- The pilot omits token embeddings, convolutions, Engram table rows,
  vision and MTP.
  Missing names use uniform weights in the current packer. Confirm the
  source names before interpreting a calibrated run.

```sh
linfer-pack pack plan.json matrices.safetensors train-calibration/imatrix.dat candidate.linfer
```

The example requires an existing matching 2-D source and packing plan.
Synthetic tests compare captured moments against independent forwards.
Neither capture nor parser success establishes a quality gain.
