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
