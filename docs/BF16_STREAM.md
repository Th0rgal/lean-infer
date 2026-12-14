# Layer-at-a-time Qwen4 reference

[quality_stream.py](../scripts/quality_stream.py) writes the [quality trace](QUALITY.md)
from a local, immutable `Qwen/Qwen4-35B-A3B` snapshot at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. Use the original config, shard
index, all 33 safetensors files, `tokenizer_config.json` and `tiktoken.model`.
Verify the shard hashes against a trusted source before admitting a run.
The script pins the config, index, tokenizer, corpus and token hashes, checks
all 4,096 IDs with the installed tokenizer and verifies all 33 shard hashes against the pinned LFS object IDs.
It runs offline without checkpoint Python code.

The [pinned metadata](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/c93e56b88723044caa5fb44d752795e41f7a0cc8)
lists 56,823,261,808 BF16 and 35 I64 elements. The shard 33 header
identifies layer 0's `linear_attn.A_log` as BF16 with shape `[32]`.
Transformers 5.27.1 has no Qwen4 parameter exceptions for a BF16 load.
The streaming loader rejects F32 checkpoint weights and any unresolved
meta buffers. The independent RoPE frequencies are generated in float32.

Use an isolated allocation. The tested synthetic CPU environment used Python
3.14, PyTorch 2.15.0+cpu, Transformers 5.27.1, safetensors 0.8.0 and NumPy
2.5.5. Keep the reference stack free of optional fused kernels. Generate
`tokens.u32` as described in [QUALITY.md](QUALITY.md) and run from the repo root.

```sh
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python3 -B tests/quality_stream_test.py
python3 -B scripts/quality_stream.py "$CHECKPOINT" "$TEXT" tokens.u32 reference
python3 -B scripts/quality.py tokens.u32 reference > bf16.json
python3 -B scripts/quality.py tokens.u32 reference --candidate candidate \
  --layers 40 --log server.log > differential.json
```

For GPU offload append `--device cuda:0 --cuda-budget-mib "$ALLOCATED_MIB"`
to the capture command. The device must support native BF16. A positive
budget is mandatory for CUDA and invalid for CPU. Before hashing the
snapshot the script checks device availability, BF16 support and free
CUDA memory, then caps the PyTorch allocator. It checks free memory again
after verification. Account separately for
CUDA context, external kernels, host allocations and filesystem cache.
Use externally enforced resource limits. The hash pass reads the entire
snapshot and can disturb shared storage and caches.

## Execution and bounds

The script mirrors the unpadded, no-cache text path in
`transformers.models.qwen4_moe.modeling_qwen4_moe`. Each of eight independent
511-input sequences starts at position zero. It uses official rotary,
mask, decoder and hyper-connection modules. The rotary frequency buffers
keep their original float32 precision. The final linear projection runs in
at most 32 scored rows per call. Vision and speculative MTP weights do
not participate in teacher-forced scoring.

Each decoder is constructed on the meta device and assigned checked
checkpoint tensors. Each layer runs across the eight windows before the
next layer loads. The 256 experts alone occupy 1.5 GiB per decoder in BF16.
Across the pinned decoder shapes the largest layer requires 1,744,392,856
bytes of BF16 weights and integer buffers excluding the PLE table. This is
a shape calculation. The eight residual tensors together occupy about
64 MiB. Temporaries and the library runtime add to peak RSS. The original
PLE embedding uses 40,960,917,504 bytes across 128 ordered shards. The official n-gram module calculates
lookup indices, then the sparse adapter gathers those rows from one
memory-mapped CPU shard at a time. It stages IDs on CPU and returns gathered
rows to the caller's device. Its result has at most 511 × 2,048 BF16
values per call. This approach can populate the OS page cache.
Allow over 7.4 GB of free disk for the trace. Discard incomplete captures.

The synthetic CPU test covers two complete windows, gated DeltaNet, indexed
attention, PLE, MoE, post-MLP residuals and scored logits. It also checks
numeric shard ordering, bounds, shape rejection, an altered F32 `A_log`
and mocked CUDA resource checks. Synthetic equivalence
does not establish checkpoint quality, full-scale memory use or CUDA
equivalence. Validate per-layer cosines and PPL with the frozen protocol
before making model-selection decisions.

## Router observations

Add `--routes` to capture the official decoder's top eight expert IDs in rank
order for all 4,088 teacher-forced inputs. `routes.csv` contains 1,308,160
data rows. The token index skips each window's final unconsumed target.
The window and position columns identify the original input. Use only a
completed capture and verify the CSV digest in `capture.json`.

```sh
python3 scripts/replay_experts.py reference/routes.csv --origin captured --bits 3 > replay.json
```

This simulation serializes teacher-forced routes as scalar requests with
a continuous cache across windows. The reference itself resets model state
at every window. Hardware request order, batched prefill reuse and the routes
of a quantized autoregressive model can differ. These evaluation traces must
remain held out from calibration and expert placement training.
