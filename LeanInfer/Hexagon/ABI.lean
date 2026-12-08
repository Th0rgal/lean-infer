import LeanNative.Backend.LLVMAst

namespace LeanInfer.Hexagon

open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

/-- Closed 5-micro-kernel CDSP leaf ABI registry (`c/hexagon_v79_kernels.c`).
    Freestanding `LLVMModule`s emitted by `LeanInferHexagon` may call ONLY internal functions
    or exact signature-matched entries in this table (`0` `malloc`, `0` `lean_*` runtime calls). -/
def cdspLeafExterns : List LLVMExtern := [
  -- 1. Fused HVX RMSNorm + optional 11-stage Walsh-Hadamard outlier rotation in VTCM
  { name     := "linfer_hvx_rmsnorm_fwht"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32] },
  -- 2. Bit-plane HVX `vlut32` unpack + HMX 32x32 quantized tile GEMM (`M = 1..8` or prefill chunk)
  { name     := "linfer_hmx_gemm_qtile"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32] },
  -- 3. Fused HVX SwiGLU + top-K MoE router / residual accumulation inside VTCM
  { name     := "linfer_hvx_moe_router_swiglu"
    retTy    := .int .i32
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32] },
  -- 4. VTCM-pinned 1 MiB HMX chunked WY Gated DeltaNet recurrence step
  { name     := "linfer_hmx_deltanet_chunk"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32] },
  -- 5. VTCM block-4 top-512 causal Qwen Sparse Attention (QSA) FlashAttention
  { name     := "linfer_hvx_qsa_block4_flash"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32] },
  -- 6. QuRT asynchronous user-DMA ping-pong transfer (`DDR rpcmem bank -> VTCM slot` + barrier)
  { name     := "linfer_vtcm_dma_pingpong"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .int .i32, .int .i32] }
]

end LeanInfer.Hexagon
