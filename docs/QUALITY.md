# Replaying Qwen4 quality off-device

Use a frozen, detokenized WikiText-2 test file and the matching checkpoint tokenizer.
The historical corpus SHA-256 is `9971cc81cf2e5429c48844a0e64b1b32f333486d28d9407a17f76aad3e1b761a`.
The historical `tiktoken.model` SHA-256 is `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`.
Record the SHA-256 of every evaluated binary, checkpoint shard, tokenizer, corpus,
packed model and Engram shard alongside the receipt. Keep the two models' source
revision, token order and scoring positions fixed. Use a separate calibration set.

## Frozen protocol

[ServeCli](../LeanInfer/Host/ServeCli.lean) encodes the whole plain UTF-8 input
with special-token recognition disabled, then takes the first 4,096 IDs. There is
no added BOS, EOS, chat template or newline normalization.
[evalPerplexity](../LeanInfer/Host/Runtime.lean) resets the cache for each of
eight non-overlapping 512-token windows. Each forward consumes local IDs 0–510.
After warming up on 0–255, logit rows 256–510 predict targets **257–511**
(zero-based). This gives 255 predictions per window and 2,040 in total.

Compute `exp(sum(-log p(target)) / 2040)` over all targets. An arithmetic
average of window perplexities would give a different statistic. Windows
of at least 64 with enough input ignore a final partial window. For shorter
inputs or widths below 64, the diagnostic path scores every transition with
a one-token overlap between windows. This path cannot establish the quality gate.

## Capture

Run from the repository root with a built tokenizer module and the Lean version
in `lean-toolchain`. The two independent tokenizers must produce exactly the same
prefix. A mismatch stops the BF16 capture and reports the first discrepant ID.

```sh
sha256sum "$CHECKPOINT/tiktoken.model" "$TEXT" "$SERVE" "$MODEL" "$ENGRAM"
lake env lean --run scripts/quality_tokens.lean "$CHECKPOINT/tiktoken.model" "$TEXT" 4096 tokens.u32
"$SERVE" --model "$MODEL" --engram "$ENGRAM" --tokenizer "$CHECKPOINT/tiktoken.model" \
  --ppl-eval "$TEXT" --ppl-window 512 --ppl-max-tokens 4096 --ppl-trace candidate > server.log 2>&1
```

Use `umask 077` and a new path in a private parent directory for `--ppl-trace`. The runtime requires complete
windows of width at least 64 for trace export. Omit the option for a log-only
comparison. Check the server exit code before comparing. The server log contains
**cumulative** scores. Preserve both output streams. A different tokenizer,
the wrong scoring offset or a window reset bug can change PPL independently
of quantization.

The optional BF16 writer requires Python 3.11+, PyTorch, NumPy, Accelerate,
Transformers with native support for this checkpoint, and a complete local
safetensors directory. Pin the packages and checkpoint revision in the run
environment. The writer refuses remote model code. If the architecture needs
a custom loader, export the format below from an independently reviewed
reference implementation. Never substitute another model.

```sh
python3 scripts/quality_bf16.py "$CHECKPOINT" "$TEXT" tokens.u32 reference \
  --device cuda:0 --cuda-budget-mib "$ALLOCATED_MIB"
python3 scripts/quality.py tokens.u32 reference --log server.log > quality.json
```

Use a dedicated capacity allocation. This writer places the entire checkpoint
on one device with eager attention, BF16 weights and no cache. CUDA checks
the shard sizes and free memory against the specified budget and sets the
PyTorch allocator fraction. This does not account for all GPU or host
allocations. Allow for workspace, activation tensors, tokenizer, other services
and file cache. Use `--device cpu` on a sufficiently large CPU worker instead.
A failed capture should be discarded. The writer creates a fresh directory
and writes `complete` last. Hashes of the top-level inputs, versions,
command and timestamps in `capture.json` belong with the output.

For layer comparisons, first confirm the module returns the post-MLP residual
streams in the correct order. Then add `--layer-path model.layers --layers 40`
to the BF16 command, substituting the verified module path. Each module must
be called exactly once per window. The tensor or first tuple element must
be shaped `[1,511,4,2048]` or an equivalent contiguous feature flattening.
Hooks do not infer stream order or transpose axes.

## Common trace directory

Numeric arrays are headerless, little-endian, row-major, in window order.
After closing all outputs, write a final `complete` file containing the
decimal score count followed by a single LF (here `2040`).

| File | Shape for this protocol | Meaning |
| --- | --- | --- |
| `tokens.u32` | 4096 | Evaluated IDs including targets |
| `targets.u32` | 2040 | Absolute target **positions**, 257–511, 769–1023, …, 3841–4095 |
| `scored_ids.u32` | 2040 | New host traces only. Vocabulary IDs passed to the native scorer |
| `nll.f64` | 2040 | New host traces only. Native per-row losses before chunk reduction |
| `logits.f32` | 2040 × 248320 | Pre-softmax logits for the corresponding targets, ascending vocabulary ID |
| `layer-000.f32` … `layer-039.f32` | 4088 × 8192 each | Optional post-MLP residuals, all 511 inputs per window, stream then channel |

Each trace uses about 2.03 GB for logits and another 5.36 GB for all
layers. Use a private output directory. Traces can reveal the evaluation
data. For a runtime capture, append the input rows after each layer's
residual update, and the scored rows after the output projection. Export
the actual token IDs and target positions used by that implementation.
A PPL log alone cannot reconstruct these tensors.

```sh
python3 scripts/quality.py tokens.u32 reference --candidate candidate \
  --layers 40 --log server.log > differential.json
```

Omit `--layers 40` to skip layer checks and compare only logits. The reader runs with
Python's standard library. It checks shapes, finite values, IDs, target
positions, cumulative markers and counts. It reports stable log-sum-exp
NLL, teacher-forced top-1 agreement, logit RMSE and maximum absolute error,
and per-layer minimum and mean cosine with the worst absolute input position.
A zero-norm activation has undefined cosine and is rejected. Compare the
earliest divergence first. A late slope in cumulative PPL can hide a single
bad prediction. Per-target losses align with `targets.u32`.

A successful command means that the traces were readable. Inspect PPL
(**strictly below 5.25** for the fixed corpus), matched llama.cpp quality,
per-layer rows below 0.9995 and the signed log-minus-trace deltas. Account for
six-decimal server display and floating-point reduction order. If the BF16
reference misses the PPL target, preserve that result and investigate the
protocol before changing any acceptance criterion. Teacher-forced top-1
agreement does not test autoregressive generation or speculative rollback.

## Verify the native scoring path

On a new `--ppl-trace` capture, verify the actual scored IDs and row losses
with the independent Python scorer. This strict mode requires the frozen
4,096-ID WikiText-2 prefix, eight 512-token windows, vocabulary 248,320 and
a runtime candidate. Old traces remain readable without this switch.

```sh
python3 scripts/quality.py tokens.u32 reference --candidate candidate \
  --native-scores --log server.log > native-differential.json
```

For each row `i`, `target_positions[i]` indexes the corpus, `target_ids[i]`
is the token there, and both reports give `nll[i]`, `top1[i]` and
`target_rank[i]`. Rank is one-based, with smaller vocabulary IDs winning
exact ties. The candidate also records `native_nll[i]`. The scorer rejects
an ID mismatch, a negative or nonfinite loss or a difference above 1e-9
nats between native loss and independent replay of the **same candidate
logits**. This tolerance allows for FP64 summation order over the vocabulary.
An error names the first affected target. Check those diagnostics before
interpreting model differences.

Use `first_top1_disagreement` and `first_target_rank_disagreement` to locate
prediction changes between models. Each is an absolute target position or
`null`. These differences may be genuine model differences. They do not
by themselves establish an alignment error. The log comparison and the
quality thresholds above still apply.

## Tests

```sh
python3 -B tests/quality_test.py
bash tests/quality_tokens.sh
```

The synthetic tests exercise scoring, alignment and differential checks.
The Lean smoke test compiles only the tokenizer module in a temporary directory.
Real BF16 inference and representative layer comparisons need the corresponding
artifacts and hardware.

## Comparing with llama.cpp

The pinned upstream [perplexity implementation](https://github.com/ggml-org/llama.cpp/blob/0980447e53de96698b19db261baba9a21d6a3707/tools/perplexity/perplexity.cpp#L450-L570)
can insert BOS at each window start depending on vocabulary configuration.
Compare the actual ID stream and reset behavior before using an upstream
score. The raw WikiText archive and the historical detokenized test text
also have different hashes. Keep their results separate.

## Reconstructing the historical corpus

Run from the repository root with a local copy of the tokenizer from
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
The helper verifies fixed SHA-256 digests before using the ZIP or executing
the pinned lm-evaluation-harness Python preprocessor. It passes the entire
UTF-8 test split as a single page. Splitting on lines first changes the result.

```sh
curl -fsSL https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip -o wiki.zip
curl -fsSL https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/a7286607ee29e2002382140a68dd3f4dba405b60/lm_eval/tasks/wikitext/preprocess_wikitext.py -o wiki.py
python3 -I scripts/quality_corpus.py wiki.zip wiki.py "$CHECKPOINT/tiktoken.model" wiki_test_detok.txt
lake env lean --run scripts/quality_tokens.lean "$CHECKPOINT/tiktoken.model" wiki_test_detok.txt 4096 prefix.u32
python3 -I scripts/quality_corpus.py wiki.zip wiki.py "$CHECKPOINT/tiktoken.model" replay.txt --tokens prefix.u32
cmp replay.txt wiki_test_detok.txt
```

The expected prefix SHA-256 is `f2637866b2783397da8ab3a81fb51bfd52269a1d4ff148fa07dee7536c198246`.
Lean and the offline Transformers 5.27.1 tokenizer with tiktoken 0.14.0 agreed
on all 4,096 IDs. The independent tokenizer emitted 284,768 IDs on the complete
file. This check covers input identity only. BF16 inference still requires
the checkpoint weights and an independent forward pass.
