/*
 * linfer_abi.h — Closed C / CDSP leaf micro-kernel & FastRPC doorbell ABI for lean-infer.
 * Every symbol declared here corresponds 1-to-1 to `LeanInfer/Hexagon/ABI.lean` (`cdspLeafExterns`)
 * and is line-locked in `TRUSTED.md` (checked by `linfer lint`).
 */
#ifndef LINFER_ABI_H
#define LINFER_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Fused 1024-bit HVX RMSNorm + optional 11-stage Walsh-Hadamard transform inside VTCM. */
void linfer_hvx_rmsnorm_fwht(
    void *vtcm_act_inout,
    const void *norm_weight_ptr,
    void *vtcm_scratch,
    int32_t batch_tokens,
    int32_t hidden_dim,
    int32_t apply_fwht);

/* 2. Bit-plane HVX `vlut32` unpack + HMX 32x32 quantized tile GEMM (`hq2Had`/`hq3Had`/`hq4Tile`). */
void linfer_hmx_gemm_qtile(
    const void *vtcm_act_in,
    const void *vtcm_weight_tile,
    void *vtcm_out,
    int32_t m_tokens,
    int32_t n_cols,
    int32_t k_cols,
    int32_t quant_bits);

/* 3. Fused HVX SwiGLU + top-K MoE router / residual accumulation inside VTCM. */
int32_t linfer_hvx_moe_router_swiglu(
    void *vtcm_residual_inout,
    const void *vtcm_expert_out,
    void *vtcm_router_scratch,
    int32_t batch_tokens,
    int32_t hidden_dim,
    int32_t top_k);

/* 4. VTCM-pinned 1 MiB HMX chunked WY Gated DeltaNet recurrence step. */
void linfer_hmx_deltanet_chunk(
    void *vtcm_state_1mb,
    const void *vtcm_qkv_beta,
    void *vtcm_attn_out,
    int32_t chunk_tokens,
    int32_t num_val_heads);

/* 5. VTCM block-4 top-512 causal Qwen Sparse Attention (QSA) FlashAttention. */
void linfer_hvx_qsa_block4_flash(
    const void *vtcm_q,
    const void *ddr_kv_cache,
    void *vtcm_attn_out,
    int32_t batch_tokens,
    int32_t max_active_blocks);

/* 6. QuRT asynchronous user-DMA ping-pong transfer (`DDR rpcmem bank -> VTCM slot` + barrier). */
void linfer_vtcm_dma_pingpong(
    void *vtcm_dst_slot,
    const void *rpcmem_bank_src,
    int32_t byte_len,
    int32_t wait_prev_slot);

#ifdef __cplusplus
}
#endif

#endif /* LINFER_ABI_H */
