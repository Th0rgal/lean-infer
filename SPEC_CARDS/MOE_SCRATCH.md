# Routed MoE activation scratch

Repository `Th0rgal/lean-infer`, base `71fdc0bbd7db8e62279aa8506eb09b49a9b1365d`.
Covers `moe_routed_par` in `c/linfer_host_shim.c`, the native locks in
`TRUSTED.md` and `tests/moe_scratch.{c,sh}`.

## Ownership and behavior

Each worker processes a disjoint range of active experts. A hit is one
token routed to an expert. The worker must preserve the order of the
selected token rows, leave the input unchanged and write the same down
projection as separate execution of each hit.

- For one hit, the gate/up GEMM borrows the token's quantized bytes,
  scales and biases. `linfer_moe_routed` owns the arrays, finishes
  quantizing before dispatch and frees them after the join. A singleton
  still borrows its row when another expert in the same worker needs a batch.
- Multiple hits gather rows in `hit_m` order. Each worker sizes its
  activation workspace once using the largest group assigned to it.
  The two projection kernels and SwiGLU keep their original arithmetic.
  After SwiGLU finishes, the first intermediate-width slice of gate/up
  output is available as the quantizer's work row.
- A worker handling only singleton hits with intermediate width at most
  512 needs no heap allocation for activations. Its private stack buffer
  holds 1,552 floats and 512 signed bytes, totaling 6,720 bytes. A static
  assertion caps this buffer at 12 KiB. Total stack use depends on the
  compiler, target and callees.
- Wider or batched groups use one allocation with floats first and signed
  bytes last. With hidden width H, intermediate width E, largest group M
  and G equal to M for batches or zero for singletons, the layout needs
  M × (3E + 2E/64) + G × 2H/64 floats and M × E + G × H signed bytes.
  The FFI bounds H and E by 16,384 and requires multiples of 64.
  Counts use 64-bit arithmetic. A total above PTRDIFF_MAX or allocation
  failure signals an error before any expert claim. Successful allocations
  are freed on worker exit, including a failed paged read.

The parent routing buffers, final result, expert cache and paged weight
scratch are separate costs. The worker keeps the same expert slot lease
through both projections. This change leaves the Lean FFI untouched.

## Evidence

Run `bash tests/moe_scratch.sh` and `bash tests/moe_scratch.sh --sanitize`
on Linux with Lean headers and a compiler supporting ASan and UBSan.
The fixture instruments explicit worker allocations and input copies with
resident weights. It checks every output byte against one-hit execution
with independent copies and scratch arrays. It also checks input
immutability, output sentinels, noncontiguous rows, 17-hit groups,
a 576-wide singleton and forced allocation failures.

For example, one worker handling two HQ3 singleton experts at H=2048,
E=512 must make zero activation allocations and copy zero input bytes.
For one singleton plus three hits at those widths the expected result is
one 27,072-byte allocation and 6,912 input bytes copied. The fixture
excludes the quantizer's internal work-row copies from this counter.
Use `bash tests/expert_read.sh` and `bash tests/expert_cache.sh` to check
the paged and cached paths on a filesystem supporting direct reads.

The reference uses the same host GEMMs and quantizer. These executable
checks isolate row selection and storage reuse. The native code remains
trusted. No kernel theorem, end-to-end speedup or Android stack measurement
is claimed.
