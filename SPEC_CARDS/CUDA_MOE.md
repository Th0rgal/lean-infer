# Grouped CUDA expert projections

This card covers `cuda/moe.h`, `cuda/dispatch.h`, the opt-in branch of
`linfer_moe_routed` and `LeanInfer/Proofs/GroupedProjectionProofs.lean`.
The [projection contract](CUDA_PROJECTION.md) covers the device ABI.

## Invocation and scope

Build the CUDA server as described in the projection card. On admitted
hardware, set both `LINFER_CUDA_MIB` and `LINFER_CUDA_EXPERTS=1`. Leave
the expert variable unset or set it to zero for the previous dispatcher.
Use resident expert banks. Paged experts, a concurrent CDSP expert handle,
missing CUDA support, malformed options and failed driver operations
reject the requested execution. There is no fallback after a partial pair.

The original resident host banks and device copies both consume memory.
On shared-memory systems budget for both. The device slab must fit an
entire expert tensor plus the scratch for its launch. If the slab cannot
retain both tensors, uploads can recur. Inspect weight bytes and hits.
The adapter performs synchronous transfers and launches. This is a
correctness baseline for grouped execution. It does not keep intermediate
activations on the GPU.

## Data flow

The CPU sorts hits by expert and prepares the quantized input once.
For each chunk, the GPU evaluates a grouped gate/up projection. The host
applies SwiGLU, transforms and quantizes each result. A second grouped
projection computes the down rows in the same hit order. The existing
host weighted sum restores token order. Each descriptor gives the expert
and the original token index on the first launch, then the same expert
and chunk-local hit index on the second.

For example, consider two tokens selecting experts (0, 2) and (1, 2).
The first launch uses (0, 0), (1, 1), (2, 0), (2, 1). The second uses
(0, 0), (1, 1), (2, 2), (2, 3). The final two rows belong to different
tokens. One successful chunk adds two grouped completions and eight
routed rows. The counters count projection rows across both launches.
Require successful request and close, expected counts, known binary
and a real CUDA driver before claiming device execution.

## Evidence boundary

The Lean proofs bound the last matrix extent, an output slice and the
private host scratch under the chunk limits. They do not prove the C
route cursor, numeric operations, driver or hardware. Bank leases remain
live through both projections. The CUDA mutex serializes the pair and
guards slab reuse. Per-call scratch holds at most 4096 hits and 2,097,152
intermediate cells. Its bound excludes the existing route and output
storage, resident banks, driver context and device slab.

After generating the PTX include, run `bash tests/cuda_moe.sh` on Linux
with Lean headers and a shared runtime. This uses the mock driver only.
It compares against CPU results within 1e-5 × (1 + |reference|), checks
a conflicting handle and paged rejection, repeats calls for cache reuse,
and covers a 4098-hit split as well as a full-width HQ2 singleton input.
Device precision, sustained throughput and power remain unmeasured.
