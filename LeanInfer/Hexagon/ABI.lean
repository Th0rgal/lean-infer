import LeanNative.Backend.LLVMAst

namespace LeanInfer.Hexagon

open LeanNative.Backend.TargetIR
open LeanNative.Backend.LLVMAst

/-- Closed 8-micro-kernel CDSP leaf ABI registry (`c/linfer_abi.h`; C micro-kernels implemented in Waves 2–4).
    Covers Waves 1–5 operations (non-destructive `(1+w)` RMSNorm + FWHT, 4-tile super-tile HMX GEMM
    with K/N accumulation, split MoE top-K router / SwiGLU+FWHT / 4-stream Hyper-Connection & weighted
    residual accumulate, VTCM-pinned Gated DeltaNet with `conv1d` & MTP tree state branching,
    VTCM block-4 QSA FlashAttention with RoPE/QK-Norm/indexer/MTP tree mask, and bidirectional
    `< 2^31`-offset QuRT user-DMA with explicit submit/wait channels). -/
def cdspLeafExterns : List LLVMExtern := [
  -- 1. Non-destructive HVX RMSNorm (`x * invRms * (1 + w)` optional) + Walsh-Hadamard transform
  { name     := "linfer_hvx_rmsnorm_fwht"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32] },
  -- 2. Bit-plane HVX `vlut32` unpack + HMX 32x32 4-tile super-tile GEMM with `out_stride` & `accumulate`
  { name     := "linfer_hmx_gemm_qtile"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32] },
  -- 3. Pre-DMA MoE router softmax / sigmoid + top-K expert ID & weight selection
  { name     := "linfer_hvx_moe_route_topk"
    retTy    := .int .i32
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32] },
  -- 4. Inter-GEMM HVX SwiGLU (`silu(gate) * up`) + optional FWHT before quantized `down_proj`
  { name     := "linfer_hvx_swiglu_fwht"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32] },
  -- 5. 4-stream Hyper-Connection mixer & MoE/shared-expert weighted residual scatter-accumulate
  { name     := "linfer_hvx_hc_weighted_accum"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32] },
  -- 6. VTCM-pinned HMX chunked WY Gated DeltaNet (`state_1mb` + `conv_state` + decay/gate + MTP tree parent)
  { name     := "linfer_hmx_deltanet_chunk"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32] },
  -- 7. VTCM block-4 top-512 causal QSA FlashAttention (RoPE-64, QK-Norm, KV append, MTP tree mask)
  { name     := "linfer_hvx_qsa_block4_flash"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32] },
  -- 8. Bidirectional QuRT user-DMA transfer + explicit channel submit (`-1` = none) & wait (`-1` = none) fence
  { name     := "linfer_vtcm_dma_transfer"
    retTy    := .void
    paramTys := [.ptr 0, .ptr 0, .int .i32, .int .i32, .int .i32, .int .i32, .int .i32] }
]

end LeanInfer.Hexagon
