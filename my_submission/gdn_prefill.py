"""Chunkwise-parallel Gated DeltaNet prefill (T4 sm_75, pure CUDA + cuBLAS Tensor Cores):
1. CUDA fused_prep_decay_64 -> q, k, qd, kd, kb, rhs=[vb, kbe] (fp16), gc_all, gc_last (fp32)
2. CUDA fused_kkt_tri_inv_64 -> lower-tri kb@k^T + 16->32->64 WMMA tri-inverse (no A_raw HBM)
3. cuBLAS fp16 bmm -> uw = (I + L)^{-1} rhs; CUDA WMMA chunk_fwd_h_wmma (V_BLOCK=64) -> h_all, vn, state
4. CUDA fused_causal_qk_64 -> lower-tri q@k^T * causal_decay (no qk_raw HBM)
5. cuBLAS fp16 bmm/baddbmm_ + CUDA epilogue -> o [B, T, H, D] bf16 (or fused gated RMSNorm fp16)
"""
import torch

CHUNK = 64


def _gdn_prefill_core(
    qkv, A_log, dt_bias,
    prep_fn, fused_kkt_inv_fn, fwd_h_fn, fused_causal_qk_fn, finish_fn,
):
    B, T, C_in = qkv.shape
    H = A_log.shape[0]
    D = C_in // (3 * H)
    n_chunks = (T + CHUNK - 1) // CHUNK
    T_pad = n_chunks * CHUNK
    BH = B * H
    N = BH * n_chunks

    q_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    k_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    qd = torch.empty_like(q_h)
    kd = torch.empty_like(k_h)
    kb = torch.empty_like(k_h)
    rhs = torch.empty((N, CHUNK, 2 * D), device=qkv.device, dtype=torch.float16)
    gc_all = torch.empty((N, CHUNK), device=qkv.device, dtype=torch.float32)
    gc_last = torch.empty((BH, n_chunks), device=qkv.device, dtype=torch.float32)

    prep_fn(q_h, k_h, qd, kd, kb, rhs, gc_all, gc_last, B, T, T_pad, n_chunks, H, D)

    A_inv = torch.empty((N, CHUNK, CHUNK), device=qkv.device, dtype=torch.float16)
    fused_kkt_inv_fn(kb, k_h, gc_all, A_inv, N)
    uw = torch.bmm(A_inv, rhs)

    h_all = torch.empty((N, D, D), device=qkv.device, dtype=torch.float16)
    vn = torch.empty((N, CHUNK, D), device=qkv.device, dtype=torch.float16)
    state_out = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32)

    fwd_h_fn(uw, kd, gc_last, h_all, vn, state_out, BH, T_pad, n_chunks)

    attn = torch.empty((N, CHUNK, CHUNK), device=qkv.device, dtype=torch.float16)
    fused_causal_qk_fn(q_h, k_h, gc_all, attn, N)

    o_h = torch.bmm(qd.view(N, CHUNK, D), h_all)
    o_h.baddbmm_(attn, vn)

    out = finish_fn(o_h, B, T, T_pad, H, D)
    return out, state_out


def gdn_prefill_cuda(
    qkv, a, b, A_log, dt_bias,
    fused_prep_decay_fn, fused_kkt_inv_fn, fwd_h_fn, fused_causal_qk_fn, cast_transpose_fn,
):
    def prep_fn(q_h, k_h, qd, kd, kb, rhs, gc_all, gc_last, B, T, T_pad, n_chunks, H, D):
        fused_prep_decay_fn(
            qkv, a, b, A_log, dt_bias,
            q_h, k_h, qd, kd, kb, rhs, gc_all, gc_last,
            B, T, T_pad, n_chunks, H, D,
        )

    def finish_fn(o_h, B, T, T_pad, H, D):
        o_out = torch.empty((B, T, H, D), device=qkv.device, dtype=qkv.dtype)
        cast_transpose_fn(o_h, o_out, B, T, T_pad, H, D)
        return o_out

    return _gdn_prefill_core(
        qkv, A_log, dt_bias,
        prep_fn, fused_kkt_inv_fn, fwd_h_fn, fused_causal_qk_fn, finish_fn,
    )


def gdn_prefill_qzba_fp16_cuda(
    qkv, qzba, A_log, dt_bias, norm_w, C, Z_dim, H, eps,
    fused_prep_decay_qzba_fn, fused_kkt_inv_fn, fwd_h_fn, fused_causal_qk_fn, cast_norm_fn,
):
    qzba_stride = C + Z_dim + 2 * H
    z_off, b_off, a_off = C, C + Z_dim, C + Z_dim + H

    def prep_fn(q_h, k_h, qd, kd, kb, rhs, gc_all, gc_last, B, T, T_pad, n_chunks, H_, D):
        fused_prep_decay_qzba_fn(
            qkv, qzba, qzba_stride, b_off, a_off, A_log, dt_bias,
            q_h, k_h, qd, kd, kb, rhs, gc_all, gc_last,
            B, T, T_pad, n_chunks, H_, D,
        )

    def finish_fn(o_h, B, T, T_pad, H_, D):
        y_out = torch.empty((B, T, Z_dim), device=qkv.device, dtype=torch.float16)
        cast_norm_fn(o_h, qzba, norm_w, y_out, B, T, T_pad, H_, qzba_stride, z_off, eps)
        return y_out

    return _gdn_prefill_core(
        qkv, A_log, dt_bias,
        prep_fn, fused_kkt_inv_fn, fwd_h_fn, fused_causal_qk_fn, finish_fn,
    )