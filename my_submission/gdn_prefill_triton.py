"""Chunkwise-parallel Gated DeltaNet prefill (autotuned for T4 sm_75):
1. CUDA prepare_gdn_prefill -> q, k, v (fp16), g, beta (fp32)
2. Triton _chunk_decay_prep_kernel -> gc_last, qd, kd, vb, kbe, kb, decay_mat
3. cuBLAS fp16 bmm -> A = (kb @ k^T) * decay, attn = (q @ k^T) * decay
4. Batched solve_triangular on [vb, kbe] -> uw in one cuBLAS call (strided, zero-copy)
5. Autotuned Triton _chunk_state_fwd_kernel (V_BLOCK=16/32, num_warps=2/4/8) -> o, state
"""
import torch
import triton
import triton.language as tl

CHUNK = 64


@triton.jit
def _chunk_decay_prep_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    qd_ptr, kd_ptr, vb_ptr, kbe_ptr, kb_ptr, decay_ptr, gc_last_ptr,
    T_pad, n_chunks,
    D: tl.constexpr, C: tl.constexpr, K_BLK: tl.constexpr,
):
    c_idx = tl.program_id(0)
    bh = tl.program_id(1)

    t_offs = c_idx * C + tl.arange(0, C)
    i_offs = tl.arange(0, C)

    gb_base = bh * T_pad + t_offs
    g_val = tl.load(g_ptr + gb_base)
    beta_val = tl.load(beta_ptr + gb_base)
    gc = tl.cumsum(g_val, axis=0)

    gc_last = tl.sum(tl.where(i_offs == C - 1, gc, 0.0), axis=0)
    tl.store(gc_last_ptr + bh * n_chunks + c_idx, gc_last)

    exp_gc = tl.exp(gc)
    exp_gc_diff = tl.exp(gc_last - gc)

    for k0 in range(0, D, K_BLK):
        d_offs = k0 + tl.arange(0, K_BLK)
        qkv_base = (bh * T_pad + t_offs[:, None]) * D + d_offs[None, :]
        q = tl.load(q_ptr + qkv_base)
        k = tl.load(k_ptr + qkv_base)
        v = tl.load(v_ptr + qkv_base)

        tl.store(qd_ptr + qkv_base, (q.to(tl.float32) * exp_gc[:, None]).to(tl.float16))
        tl.store(kd_ptr + qkv_base, (k.to(tl.float32) * exp_gc_diff[:, None]).to(tl.float16))
        tl.store(vb_ptr + qkv_base, (v.to(tl.float32) * beta_val[:, None]).to(tl.float16))
        tl.store(kbe_ptr + qkv_base, (k.to(tl.float32) * (beta_val * exp_gc)[:, None]).to(tl.float16))
        tl.store(kb_ptr + qkv_base, (k.to(tl.float32) * beta_val[:, None]).to(tl.float16))

    diff = gc[:, None] - gc[None, :]
    causal_le = i_offs[:, None] >= i_offs[None, :]
    decay = tl.where(causal_le, tl.exp(tl.where(causal_le, diff, 0.0)), 0.0)
    mat_base = ((bh * n_chunks + c_idx) * C + i_offs[:, None]) * C + i_offs[None, :]
    tl.store(decay_ptr + mat_base, decay)


@triton.autotune(
    configs=[
        triton.Config({"V_BLOCK": 16}, num_warps=2),
        triton.Config({"V_BLOCK": 16}, num_warps=4),
        triton.Config({"V_BLOCK": 32}, num_warps=4),
        triton.Config({"V_BLOCK": 32}, num_warps=8),
    ],
    key=["n_chunks"],
)
@triton.jit
def _chunk_state_fwd_kernel(
    uw_ptr, qd_ptr, kd_ptr, attn_ptr, gc_last_ptr,
    o_ptr, state_ptr,
    T, T_pad, n_chunks, H,
    D: tl.constexpr, V_BLOCK: tl.constexpr, C: tl.constexpr,
):
    v_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    v_offs = v_tile * V_BLOCK + tl.arange(0, V_BLOCK)
    k0_offs = tl.arange(0, 64)
    k1_offs = 64 + tl.arange(0, 64)
    c_offs = tl.arange(0, C)

    S0 = tl.zeros([64, V_BLOCK], dtype=tl.float32)
    S1 = tl.zeros([64, V_BLOCK], dtype=tl.float32)

    for c_idx in range(n_chunks):
        t_offs = c_idx * C + c_offs
        row_base = bh * T_pad + t_offs[:, None]
        uw_row = row_base * (2 * D)

        # uw has shape [BH*T_pad, 2*D]: u is [:, :D], w is [:, D:]
        u_i = tl.load(uw_ptr + uw_row + v_offs[None, :]).to(tl.float32)
        w0 = tl.load(uw_ptr + uw_row + D + k0_offs[None, :])
        w1 = tl.load(uw_ptr + uw_row + D + k1_offs[None, :])
        vn = u_i - tl.dot(w0, S0.to(tl.float16)) - tl.dot(w1, S1.to(tl.float16))
        vn_h = vn.to(tl.float16)

        qd0 = tl.load(qd_ptr + row_base * D + k0_offs[None, :])
        qd1 = tl.load(qd_ptr + row_base * D + k1_offs[None, :])
        attn_i = tl.load(attn_ptr + ((bh * n_chunks + c_idx) * C + c_offs[:, None]) * C + c_offs[None, :])
        o_i = tl.dot(qd0, S0.to(tl.float16)) + tl.dot(qd1, S1.to(tl.float16)) + tl.dot(attn_i, vn_h)

        o_ptrs = o_ptr + (((b * T + t_offs[:, None]) * H + h) * D + v_offs[None, :])
        tl.store(o_ptrs, o_i.to(tl.bfloat16), mask=t_offs[:, None] < T)

        cd_i = tl.exp(tl.load(gc_last_ptr + bh * n_chunks + c_idx))
        kd0 = tl.load(kd_ptr + row_base * D + k0_offs[None, :])
        kd1 = tl.load(kd_ptr + row_base * D + k1_offs[None, :])
        S0 = S0 * cd_i + tl.dot(tl.trans(kd0), vn_h)
        S1 = S1 * cd_i + tl.dot(tl.trans(kd1), vn_h)

    s0_ptrs = state_ptr + (bh * D + k0_offs[:, None]) * D + v_offs[None, :]
    s1_ptrs = state_ptr + (bh * D + k1_offs[:, None]) * D + v_offs[None, :]
    tl.store(s0_ptrs, S0)
    tl.store(s1_ptrs, S1)


def gdn_prefill_triton(qkv, a, b, A_log, dt_bias, prepare_fn):
    B, T, C_in = qkv.shape
    H = A_log.shape[0]
    D = C_in // (3 * H)
    n_chunks = (T + CHUNK - 1) // CHUNK
    T_pad = n_chunks * CHUNK
    BH = B * H
    N = BH * n_chunks

    q_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    k_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    v_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    g_f = torch.empty((B, H, T_pad), device=qkv.device, dtype=torch.float32)
    beta_f = torch.empty((B, H, T_pad), device=qkv.device, dtype=torch.float32)

    prepare_fn(qkv, a, b, A_log, dt_bias, q_h, k_h, v_h, g_f, beta_f, B, T, T_pad, H, D)

    qd = torch.empty_like(q_h)
    kd = torch.empty_like(k_h)
    vb = torch.empty_like(v_h)
    kbe = torch.empty_like(k_h)
    kb = torch.empty_like(k_h)
    decay = torch.empty((N, CHUNK, CHUNK), device=qkv.device, dtype=torch.float32)
    gc_last = torch.empty((B, H, n_chunks), device=qkv.device, dtype=torch.float32)

    _chunk_decay_prep_kernel[(n_chunks, BH)](
        q_h, k_h, v_h, g_f, beta_f,
        qd, kd, vb, kbe, kb, decay, gc_last,
        T_pad, n_chunks, D=D, C=CHUNK, K_BLK=64, num_warps=4,
    )

    k_t = k_h.view(N, CHUNK, D).transpose(-1, -2)
    A = torch.bmm(kb.view(N, CHUNK, D), k_t).float() * decay
    attn = (torch.bmm(q_h.view(N, CHUNK, D), k_t).float() * decay).to(torch.float16)

    rhs = torch.cat([vb.view(N, CHUNK, D), kbe.view(N, CHUNK, D)], dim=-1).float()
    uw = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True).to(torch.float16).contiguous()

    o_out = torch.empty((B, T, H, D), device=qkv.device, dtype=qkv.dtype)
    state_out = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32)
    grid = lambda meta: (D // meta["V_BLOCK"], BH)
    _chunk_state_fwd_kernel[grid](
        uw, qd, kd, attn, gc_last,
        o_out, state_out,
        T, T_pad, n_chunks, H, D=D, C=CHUNK,
    )
    return o_out, state_out
