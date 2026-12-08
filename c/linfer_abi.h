/*
 * linfer_abi.h — Closed 8-micro-kernel CDSP & FastRPC doorbell ABI for lean-infer.
 * Every symbol declared here corresponds 1-to-1 to `LeanInfer/Hexagon/ABI.lean` (`cdspLeafExterns`)
 * and is line-count + FNV-1a-64 content-locked in `TRUSTED.md` (checked by `linfer lint`).
 */
#ifndef LINFER_ABI_H
#define LINFER_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Non-destructive 1024-bit HVX `(1+w)` RMSNorm + optional Walsh-Hadamard transform in VTCM. */
void linfer_hvx_rmsnorm_fwht(
    const void *vtcm_act_in,
    void *vtcm_act_out,
    const void *norm_weight_ptr,
    void *vtcm_scratch,
    int32_t batch_tokens,
    int32_t hidden_dim,
    int32_t eps_micro,
    int32_t mode_flags);

/* 2. Bit-plane HVX `vlut32` unpack + HMX 32x32 4-tile super-tile GEMM with stride & accumulate. */
void linfer_hmx_gemm_qtile(
    const void *vtcm_act_in,
    const void *vtcm_super_tiles,
    void *vtcm_out,
    int32_t m_tokens,
    int32_t n_cols,
    int32_t k_cols,
    int32_t out_stride,
    int32_t quant_fmt,
    int32_t accumulate);

/* 3. Pre-DMA MoE router softmax/sigmoid + top-K expert ID & normalized weight selection. */
int32_t linfer_hvx_moe_route_topk(
    const void *vtcm_router_logits,
    void *vtcm_out_exp_ids,
    void *vtcm_out_exp_weights,
    int32_t batch_tokens,
    int32_t num_experts,
    int32_t top_k,
    int32_t norm_topk_probs);

/* 4. Inter-GEMM HVX SwiGLU (`silu(gate) * up`) + optional FWHT prior to quantized `down_proj`. */
void linfer_hvx_swiglu_fwht(
    const void *vtcm_gate_in,
    const void *vtcm_up_in,
    void *vtcm_interm_out,
    void *vtcm_scratch,
    int32_t num_rows,
    int32_t interm_dim,
    int32_t fwht_mode);

/* 5. 4-stream Hyper-Connection mixer & MoE/shared-expert weighted residual scatter-accumulate. */
void linfer_hvx_hc_weighted_accum(
    void *vtcm_residual_inout,
    const void *vtcm_branch_in,
    const void *weights_or_inject,
    int32_t batch_tokens,
    int32_t dim,
    int32_t mode_flags);

/* 6. VTCM-pinned HMX chunked WY Gated DeltaNet (`state_1mb` + `conv_state` + MTP tree parent). */
void linfer_hmx_deltanet_chunk(
    void *vtcm_state_1mb,
    void *vtcm_conv_state,
    const void *vtcm_qkv_z_ab,
    const void *conv_a_dt_norm_w,
    void *vtcm_attn_out,
    const void *tree_parent_idx,
    int32_t chunk_tokens,
    int32_t num_val_heads,
    int32_t num_qk_heads,
    int32_t head_dim);

/* 7. VTCM block-4 top-512 causal QSA FlashAttention (RoPE-64, QK-Norm, KV append, MTP mask). */
void linfer_hvx_qsa_block4_flash(
    const void *vtcm_q_and_gate,
    const void *vtcm_kv_new,
    void *ddr_kv_cache,
    const void *cos_sin_qk_norm,
    const void *active_blocks,
    const void *tree_mask,
    void *vtcm_scratch,
    void *vtcm_attn_out,
    int32_t batch_tokens,
    int32_t kv_seq_len,
    int32_t max_active_blocks);

/* 8. Bidirectional QuRT user-DMA transfer (`< 2^31` offset) + explicit submit/wait channels. */
void linfer_vtcm_dma_transfer(
    void *vtcm_ptr,
    void *ddr_bank_base,
    int32_t bank_byte_offset,
    int32_t byte_len,
    int32_t direction,
    int32_t submit_channel,
    int32_t wait_channel);

#ifdef __cplusplus
}
#endif

#endif /* LINFER_ABI_H */
