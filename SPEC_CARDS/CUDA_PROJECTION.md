# Packed CUDA projection

## Scope

`cuda/projection.cu` is an opt-in projection for already quantized activations.
It consumes the same packed tiles as `host_gemm_par`. The caller supplies the
outputs of `quant_act_tiles`, including any zero padding and Hadamard transform.
The host integration is described below. Standalone tests establish no
full-model inference, CUDA speed claim or formal proof of native execution.

The kernel uses neither CUDA headers nor libdevice. Both the probe and
embedded build point Clang SDK discovery at a new empty directory. This
avoids a version diagnostic from unrelated installed CUDA toolkits while
retaining warnings as errors. It does not check JIT or driver compatibility.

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

## Grouped expert projection

Launch `linfer_grouped_projection(w,x,xs,bias,y,routes,bits,rows,groups,
inputs,experts,hits,pitch,bytes)` with block `(128,1,1)` and grid
`(ceil(rows/4),hits,1)`. The first six arguments are device pointers,
followed by six unsigned 32-bit counts and two unsigned 64-bit byte counts.
Use the dense tile format and arithmetic above. All experts share a shape
and bit width. Require 1–65536 rows, 1–1024 groups, 1–1024 experts,
1–65535 inputs and 1–65535 hits.

Let S = ceil(rows/64) × groups × (512 × bits + 128). Require a weight
allocation of at least `bytes` bytes, `pitch ≥ S` and
`(experts - 1) × pitch + S ≤ bytes` in mathematical integers. The kernel
checks the latter using division after checking `bytes ≥ S` to avoid
overflow. No trailing gap is required. Each expert begins exactly
`pitch` bytes after its predecessor.

| Buffer | Type | Length in elements |
| --- | --- | --- |
| w | bytes | bytes |
| x | signed int8 | inputs × groups × 64 |
| xs, bias each | float32 | inputs × groups |
| y | float32 | hits × rows |
| routes | uint32 | 2 × hits |

For hit h, read `(expert, input) = (routes[2h], routes[2h + 1])`.
Require zero-based indices strictly below `experts` and `inputs`.
Compute the dense projection of that input with weights at
`w + expert × pitch` and store row r at `y[h × rows + r]`.
Unsorted and duplicate routes are valid. Each hit has its own output,
including repeated uses of one input. Gating, weighting and reduction
across hits remain caller operations.

The host must check every descriptor, length, alignment and allocation
before launch, use checked size arithmetic and retain immutable inputs
plus distinct writable output through completion. In particular use
64-bit scratch offsets, since output size can exceed 4 GiB. Invalid hits
skip stores and do not produce a kernel error. A successful synchronization
cannot establish descriptor validity or exclude stale output.

Run `python3 -B tests/cuda_grouped.py > grouped.json` offline to check the
embedded PTX signature, shuffle and conversion instructions, then compare
serial grouped lane results byte for byte with a scalar decoder on 20
synthetic cases. Cases include tight and padded banks, unaligned byte
pitches, tails, repeated routes and both 1024 × 2048 and 2048 × 512
matrices. Negative controls cover descriptor bounds, shape limits,
truncation and overflow. Require exit status zero, `complete=true` and
`cuda_completed=0`. These checks leave device execution untested.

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

## Optional C driver adapter

The adapter in `cuda/driver.h` targets 64-bit little-endian Linux. It has no
server integration in this change. Its build-time generator `cuda/embed.py`
compiles the source bytes matching SHA-256
`43540ac6d377c07c6b24139a8e4ab4ef94e32791745927ce5c47fbc766357faf`.
Use a fresh private include directory and trusted toolchain and driver paths.

```sh
python3 cuda/embed.py build/cuda-include
# Compile the calling C translation unit with the following options.
# -DLINFER_ENABLE_CUDA -Ibuild/cuda-include -ldl
python3 -B tests/cuda_driver.py
```

Record the generated PTX digest alongside the executable hash. No PTX file
or kernel name is chosen at runtime. The adapter opens `libcuda.so.1` only
on explicit initialization. The application must reserve driver context,
JIT, module and allocator overhead separately from the device slab.

### Ownership and call sequence

1. Zero-initialize one `LinferCuda` per model. The caller serializes every
   operation, including the interval between a lookup and the corresponding
   projection. `linfer_cuda_open(&c, budget)` creates a private context on
   visible device 0, loads the embedded projection and allocates one device
   slab. The budget in bytes must be a multiple of four and at least 1228,
   the size of one HQ2 tile plus scratch for one row, group and token.
2. Hold an immutable bank lease with a nonzero generation-tagged ID. Validate
   the bank range and the host buffer sizes against the contract above.
   `linfer_cuda_cached(&c, bank, off, bytes, rows, groups, tokens)` returns
   nonzero only if the packed bytes at bank-relative offset `off` remain
   resident with room for this call's scratch. On a hit the caller may skip
   the read and pass a null weight pointer.
3. Call `linfer_cuda_project(&c, bank, off, w, bytes, xq, xs, bias, y, bits,
   rows, groups, tokens)`. The adapter requires the exact packed weight byte
   count. It pushes its own context for dispatch and pops it before returning.
   Successful calls synchronize and copy the output to the host. A larger
   batch or new weight can evict recently appended entries. At most 2048
   entries occupy the low end of the slab. The high end holds
   `tokens × (72 × groups + 4 × rows)` bytes of scratch. No device allocation
   occurs in the projection path.
4. Call `linfer_cuda_invalidate(&c, bank)` before reusing a bank identity,
   even on generation wrap. This removes its keys. Internal gaps become
   available again as the tail shrinks. Close the model with
   `linfer_cuda_close(&c)`. Destruction of the private CUDA context releases
   its module and slab. Check the close result before discarding the handle.

Open, project and close return zero or a positive errno. Invalid arguments
return `EINVAL`, reopening a live session returns `EBUSY`, and unavailable
drivers or symbols return `ENODEV` or `ENOSYS`. A projection that cannot fit
returns `ENOSPC` before any dispatch. Missing weights on a cache miss return
`ENOENT`. On driver failure, discard output, retain the first `error_op` and
`error_code` and close the failed session before reuse. No CPU fallback occurs
inside this adapter. Counters survive close until the next open. `stats` counts
successful weight uploads and cache hits, successful transfers by byte type,
submitted launches and completions through successful output copy.

### Evidence

`tests/cuda_driver.py` compares the embedded PTX digest with the offline probe
and pipes the same 16 native fixtures to `tests/cuda_driver.c`. The loader in
the test resolves symbols in the executable itself. The mock consumes the
launch arguments, checks bounds and uses serial lane math. Repeating an
identical projection with a null weight pointer must reproduce the native
output with one upload and one hit. A changed bank generation misses. Tests
cover exact-fit and insufficient budgets, invalidation, eviction and injected
module, allocation, copy, launch and synchronization failures. These tests do
not verify the actual CUDA ABI, JIT, context lifetime or kernel execution.

## Host runtime integration on Linux

The default build excludes the driver. To build the optional path with
a pinned projection, use a clean checkout and build directory.

```sh
python3 cuda/embed.py .lake/build/cuda
lake -R -KlinferCuda=1 build linfer-serve linfer-host-test
bash tests/cuda_runtime.sh
```

Generate the include afresh for each source or compiler change. The
generator refuses to overwrite an existing file. The integration test
preloads the CPU mock driver into the test executable on glibc. It checks
host regressions, completed launches, cache hits, uploads and close status.
Both binaries must use the same build configuration. Reconfigure with `lake -R build` when switching back. Building without
the option disables the CUDA code.

On admitted compute only, set `LINFER_CUDA_MIB` to a positive decimal
integer for the device slab. Budget separately for host weights, driver
context, generated module, CPU activations and transient paged reads.
The CUDA option applies to quantized bank projections with a zero CDSP
handle. Unset the variable to use the standard dispatcher. Driver and
capacity errors propagate to the caller. A binary built without CUDA
ignores this variable, so require actual completion counters as evidence.

The host quantizes activations. It holds a bank lease throughout the
operation and serializes the cache check, optional paged read, dispatch
and result transfer. Closing a bank drains its leases before invalidating
keys. The last close destroys the shared context and logs aggregates to
stderr. Routed experts default to CPU. See the [grouped expert option](CUDA_MOE.md)
for resident banks. Float projections, attention and recurrent state
remain on CPU. This is a hybrid execution mode. It does not
establish CUDA performance parity.

### Grouped driver contract

For grouped calls to `linfer_cuda_apply`, pass a non-null array of
`hits` pairs of uint32 and immutable weights for `experts` tightly packed
matrices. Each pair selects the expert and input row in that order.
The adapter accepts 1 through 4096 input rows and 1 through 4096 hits.
Every pair must be in bounds. It checks all pairs before pushing a
context. A null array selects the original dense one-to-one mapping.

Reserve `72 × groups × inputs + (8 + 4 × rows) × hits` bytes of scratch
at the high end of the slab. The entire expert bank must fit below it.
The key includes bank identity, offset and byte length. The host must
keep the arrays and weights unchanged until return. The driver counts
a grouped launch once submission succeeds and counts completion and
output rows only after synchronization and successful readback.

The mock repeats one input, selects a zero expert and a nonzero expert,
checks reordered output bytes, and tests invalid indices, a short slab,
cache reuse and synchronization failure. These tests cover the driver
interface. Runtime expert routing remains separate.
