# ARM64 dot products for packed projections

Base `07351a1e3a09257399b56a36ce930edcafd32949`. Applies to the GEMM dispatcher in
`c/linfer_host_shim.c`, the reduction proof in `LeanInfer/Proofs/SwizzleProofs.lean`,
the audit in `LeanInfer/Proofs/AxiomAudit.lean` and the native test in `tests/arm_dot.c`.

## Contract

Linux and Android AArch64 builds with supported compilers select SDOT only
when ASIMDDP is present at run time. Other AArch64 systems use SDOT only
when the compiler target requires it. Dispatch is initialized once, before
the pool uses the kernel. The baseline NEON path remains available.
HQ8 retains the existing split representation. Floating-point tensors
and accelerator calls do not use this specialization.

An HQ2 or HQ3 group stores eight bytes per plane. A pair of plane bytes
gives sixteen weights in increasing column order. Each bit contributes its
unsigned power of two. HQ4 pairs use low nibble first. In all three cases
the resulting unsigned level is in [0,15] and has identical signed int8
value. SDOT multiplies these levels by signed int8 activations. Each lane
sums 16 products, bounded in absolute value by 30,720. The horizontal sum
is bounded by 122,880 and fits signed int32. Scaling, bias, order of
accumulation over groups, Hadamard handling and the public ABI stay unchanged.

HQ8 collects two columns of eight plane bytes in each vector. In each
64-bit lane, three masked exchanges transpose the eight-by-eight bit
matrix. The column byte is split into its low seven bits and either 0 or
64 for the high bit. Two signed dot products and a doubling of the second
recover the unsigned dot. The reconstructed group sum has magnitude at
most 64 × 255 × 128 = 2,088,960, within int32 and exactly representable in
float32. The original activation bias is applied after reconstruction.

## Evidence and limits

`hq8_transpose_basis` checks each of 64 individual basis bits under the three
mask exchanges. `hq8_split_product` proves the scalar split identity for all
byte values and signed integer activations. These lemmas do not verify the
SIMD lookup or arbitrary combinations of bits in the compiled implementation.

`sdot64_reduction` proves that the four-lane sum of four blocks of four
integer products per lane equals the sequential sum of all 64 products.
The C unpacking, ISA selection, compiled instructions and floating-point
behavior remain trusted and covered by tests. See [TRUSTED.md](../TRUSTED.md).

Run `bash tests/arm_dot.sh` on a Linux ARM64 host with dot-product support
and Lean headers. An unsupported machine exits 77. The fixture compares
every output byte against the existing dispatcher with SDOT disabled,
including 1–18 tokens, 67 rows across three shards, high and low levels,
activation extrema and HQ8 bit-plane transposition. It also checks the timed cases.
Use `bash tests/arm_dot.sh --bench` to print paired JSON lines after one
warmup pair. The two paths alternate order. Use the same CPU affinity
and record host identity, compiler flags and competing load with the data.
These single-thread timings cover a resident 1024 × 2048 projection.
They exclude routed expert reads, activation preparation and full inference.

## I8MM unsigned-by-signed dot product

Linux and Android builds with HWCAP2_I8MM headers and a supported compiler
check AT_HWCAP2 before selecting USDOT for HQ8. Other builds keep the
SDOT or NEON paths. The I8MM extension supplies the mixed-sign instruction.
This kernel uses four sixteen-byte USDOT operations per group and does
not perform an eight-by-eight matrix multiply.

The same unpacked unsigned levels feed both paths. USDOT directly computes
the byte times signed activation products in `hq8_split_product`. Each
32-bit lane has magnitude at most 16 × 255 × 128 = 522,240. The same
`sdot64_reduction` theorem and horizontal sum bound apply. The actual
instruction and feature selection remain part of the trusted native code.

The native harness first forces the NEON and SDOT paths. When both features
are detected it runs additional SDOT versus USDOT checks on identical inputs,
including all token counts from 1 to 18. Paired benchmark records with
`usdot_ns` compare against `sdot_ns` within those records. Compare pairs
from the same process, since CPU frequency and load may vary.

## HQ2 and HQ3 table expansion

For a 64-column group SDOT reads planes 0 and 1 with one 16-byte load.
HQ3 adds an 8-byte load at offset 16. For chunk `i < 4` and lane `j < 16`,
TBL selects byte `2*i + floor(j/8)` of each plane. Indices in the
first table run from 0 to 7 for plane 0 and 8 to 15 for plane 1.
Plane 2 uses only the low eight bytes of a separate register. Testing
bit `j % 8` and masking by the plane's power of two reproduces column
`16*i + j`. This changes only the trusted expansion before SDOT.
The ARM fixture places the last group immediately before an inaccessible
page and checks all single-bit inputs and mixed inputs against scalar unpacking.

On Linux AArch64 with ASIMDDP, Lean headers and Python 3, run

```sh
python3 tests/arm_plane.py --cpu 6 --out forward.json
python3 tests/arm_plane.py --cpu 6 --reverse --out reverse.json
sha256sum forward.json reverse.json
```

The test extracts only the previous SDOT kernel and plane helper from
`299687d45a866500e35390cf706cd21c1ce6bd42`. In a shallow checkout pass
`--baseline-shim PATH` with that revision's `c/linfer_host_shim.c`.
Both methods require the pinned file SHA-256. The test compiles both
versions into one binary with the same current context, scaling and
clock, then compares every output byte. It alternates first position
across 21 paired samples after one warmup pair per shape. Each receipt
records raw wall times, sample standard deviation, nearest-rank p95,
and median paired baseline/candidate time ratio. Keep raw samples
because a shared core can introduce substantial scheduling noise.

On 2026-12-14, Linux CPU 6 (MIDR 0x611f0330), GCC 16.2.0 -O3, two runs
with opposite initial orders measured these median paired ratios.
Each cell lists forward and reverse results.

| shape (rows × columns) | tokens | HQ2 | HQ3 | HQ4 control |
|---|---:|---:|---:|---:|
| 1024 × 2048 | 1 | 1.380 / 1.349 | 1.316 / 1.336 | 1.000 / 1.001 |
| 2048 × 512 | 1 | 1.333 / 1.331 | 1.324 / 1.328 | 1.001 / 1.010 |
| 1024 × 2048 | 16 | 1.089 / 1.060 | 1.106 / 1.110 | 0.875 / 1.004 |
| 2048 × 512 | 16 | 1.065 / 1.071 | 1.080 / 1.087 | 1.003 / 1.003 |

All one-token HQ2/HQ3 cases won at least 15 of 21 pairs in both runs.
The unchanged HQ4 control varied considerably in one 16-token case.
Treat the 16-token results as inconclusive under this load. These
resident synthetic projections exclude routing, storage, activation
quantization and scheduling across workers. They establish no end-to-end
throughput, Spark measurement or phone speedup.
