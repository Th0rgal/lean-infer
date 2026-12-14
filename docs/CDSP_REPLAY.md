# Scalar CDSP execution replay

This host fixture compiles the existing `c/linfer_cdsp_skel.c` directly into a temporary test executable. Run it from the repository root with a C11 compiler, libm and `timeout`. The sanitizer run also requires address and undefined behavior sanitizer runtimes.

```sh
bash tests/cdsp_replay.sh
bash tests/cdsp_replay.sh --sanitize
```

The runner stops the executable after 30 seconds and removes it on exit. It makes no device, driver or network calls. For separate coverage of the socket and mock FastRPC provider, run `bash tests/bridge.sh` on Linux with the Lean headers available.

## Checked paths

- Method 1 runs single-token GEMV. Method 2 uses a preposted doorbell to run nine-token GEMM, accumulation, single-token replacement and shutdown. Tests exercise both absent VTCM and a host-backed aligned 8 MiB allocation with paired release. The latter exercises an eight-token tile followed by a one-token tail.
- Each scratch configuration covers HQ8, HQ4, HQ3 and HQ2. The latter three run with and without a 64-wide Hadamard transform. Four synthetic 64 × 64 weight tiles span a 128 × 128 projection. The fixture generates a known signed integer activation grid, forms inputs using an explicit Walsh matrix, packs weights from a separate integer formula, and computes a dense centered reference in double precision. Scales are powers of two. Exact output equality applies to this constructed grid. The last token is zero.
- Method 1 rejects shortened buffers. Method 2 checks short control lengths, magic, command, batch, format, dimensions, transform, alignment, offsets and truncated spans. The test checks return codes, completion sequence, unchanged bytes outside the intended output and successful reuse after rejection. Replaying a completed sequence with accumulation armed must leave the arena unchanged through idle exit.
- Direct leaf calls check bidirectional copy with sentinel bytes, BF16 RMS normalization and Hadamard, quantized GEMM with output padding, SwiGLU, four-stream accumulation and two batches of top-eight routing over 256 experts. Router inputs include ties and a NaN. IDs must match exactly, and weights for softmax and sigmoid with and without renormalization must agree with a double-precision reference within absolute error `1e-5`.
- A one-dimensional DeltaNet branch checks restoration of the parent state and rejection of an invalid parent. A five-token QSA example spans two blocks, checks cache append and compares causal attention with a diagonal tree mask. Zero queries and gates isolate the mask and head mapping.

## Boundaries

These are synthetic kernel and interface checks on the host. The router and other direct leaves run separately from the doorbell commands. No Lean-emitted graph is linked. Method 0 graph stubs abort if called. The fixture uses serial execution and the skeleton's non-Hexagon fallback. The scratch provider supplies ordinary host memory. No HVX or HMX instruction, QuRT worker, asynchronous DMA, concurrent persistent polling, physical FastRPC transport, reset or cancellation path is qualified. A recovered command here means reuse after a rejected request. The test assumes disjoint operand regions and checks selected malformed commands only.

The DeltaNet example exercises the recurrence with precomputed decay and beta, bypassing convolution. The QSA example uses zero keys and no rotation table. The results establish neither full-model numerical agreement nor deployed operation placement, throughput or energy use.
