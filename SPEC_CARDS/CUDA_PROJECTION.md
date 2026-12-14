# Packed CUDA projection

## Scope

`cuda/projection.cu` is an opt-in projection for already quantized activations.
It consumes the same packed tiles as `host_gemm_par`. The caller supplies the
outputs of `quant_act_tiles`, including any zero padding and Hadamard transform.
There is no server dispatch, full-model inference, CUDA speed claim or formal
proof of native execution in this probe.

## Contract

Launch `linfer_projection(w,x,xs,bias,y,bits,rows,groups,tokens)` with a
`(128,1,1)` block and a `(ceil(rows/4),tokens,1)` grid. The four counts are
unsigned 32-bit values. Accept HQ2_HAD, HQ3_HAD, HQ4 or HQ8 with bit widths
2, 3, 4 or 8, respectively. Require 1–300000 rows, 1–4096 tokens and
1–1024 groups of 64 input columns. The caller owns these device buffers until
completion and must supply at least the following lengths.

| Buffer | Type | Length in elements |
| --- | --- | --- |
| w | bytes | ceil(rows/64) × groups × (512 × bits + 128) |
| x | signed int8 | tokens × groups × 64 |
| xs, bias each | float32 | tokens × groups |
| y | float32 | tokens × rows |

Require aligned float buffers and a distinct writable output. Pointer bounds
are a host obligation. For row r and group g, use tile (r div 64) × groups + g,
local row l = r mod 64. Each tile holds 64 packed rows of 8 × bits bytes
followed by 64 little-endian binary16 scales. Row l uses scale l. HQ4 pairs
adjacent codes with the even code in the low nibble. Other widths store
planes of eight bytes, least significant plane first, least significant bit
first within a byte.

For token t and group g let i = t × groups + g. Each lane multiplies two
adjacent unsigned codes by the corresponding signed activations in x group i.
The warp sums 64 products exactly in int32 (absolute sum ≤ 64 × 255 × 128).
Lane zero accumulates `scale * (float(dot) * xs[i] + bias[i])` in increasing
group order and stores `y[t * rows + r]`. Bias already contains the signed
offset (−1.5, −4, −8 or −128) times the activation sum and scale. Require
finite inputs and finite intermediates. Compile without FP contraction.

## Reproduction and limits

Use Linux little-endian 64-bit, Python 3.10+, Lean headers, a C compiler with
`_Float16`, and Clang with NVPTX. Override `CC`, `LEAN_INCLUDE` or `CUDA_CLANG`
as needed. The default check compiles PTX without a CUDA SDK. It tests the
serial lane sum against the native shim byte for byte on 16 synthetic cases,
including row and column tails, zero input, multi-token batches and 2048
columns. The host path does not execute PTX shuffles or GPU half conversion.

```sh
python3 tests/cuda_projection.py > offline.json
```

Only in a governed GPU allocation with an assigned visible device 0 supporting
sm_75 PTX and a compatible Linux CUDA driver, enable device testing explicitly.

```sh
python3 tests/cuda_projection.py --gpu-budget-bytes 524288 > gpu.json
```

The runner rejects budgets below 273152 bytes before driver initialization.
It allocates one reusable device buffer of that size. The cap excludes CUDA
context, JIT, module and driver overhead. Reserve capacity separately. The
runner poisons outputs before launch and counts launches after successful
synchronization. Require exit status zero, `complete=true`, `cuda_completed=16`
and matching host and GPU hashes on all 16 cases for hardware parity. A
successful offline receipt always reports zero completed CUDA launches.
