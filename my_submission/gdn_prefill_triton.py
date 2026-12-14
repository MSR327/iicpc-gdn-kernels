"""Chunkwise-parallel Gated DeltaNet prefill:
1. CUDA prepare_gdn_prefill -> q, k, v (fp16), g, beta (fp32)
2. Triton _chunk_prep_attn_kernel (K_BLOCK=64, low register pressure) -> A, attn, qd, kd, vb, kbe, gc_last
3. Triton _solve_tril_64x64_kernel (only T_inv) -> T_inv (fp16)
4. cuBLAS fp16 matmul -> u = T_inv @ vb, w = T_inv @ kbe
5. Triton _chunk_state_fwd_kernel (V_BLOCK=32, K_BLOCK=64, zero register spill) -> o, state
"""
import torch
import triton
import triton.language as tl

CHUNK = 64


@triton.jit
def _chunk_prep_attn_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    A_ptr, attn_ptr, qd_ptr, kd_ptr, vb_ptr, kbe_ptr, gc_last_ptr,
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

    A_acc = tl.zeros([C, C], dtype=tl.float32)
    attn_acc = tl.zeros([C, C], dtype=tl.float32)

    # Loop over D in K_BLK=64 chunks to keep register usage tiny
    for k0 in range(0, D, K_BLK):
        d_offs = k0 + tl.arange(0, K_BLK)
        qkv_base = (bh * T_pad + t_offs[:, None]) * D + d_offs[None, :]
        q = tl.load(q_ptr + qkv_base)
        k = tl.load(k_ptr + qkv_base)
        v = tl.load(v_ptr + qkv_base)

        qd = (q.to(tl.float32) * exp_gc[:, None]).to(tl.float16)
        kd = (k.to(tl.float32) * exp_gc_diff[:, None]).to(tl.float16)
        vb = (v.to(tl.float32) * beta_val[:, None]).to(tl.float16)
        kbe = (k.to(tl.float32) * (beta_val * exp_gc)[:, None]).to(tl.float16)
        kb = (k.to(tl.float32) * beta_val[:, None]).to(tl.float16)

        tl.store(qd_ptr + qkv_base, qd)
        tl.store(kd_ptr + qkv_base, kd)
        tl.store(vb_ptr + qkv_base, vb)
        tl.store(kbe_ptr + qkv_base, kbe)

        A_acc += tl.dot(kb, tl.trans(k))
        attn_acc += tl.dot(q, tl.trans(k))

    diff = gc[:, None] - gc[None, :]
    causal_le = i_offs[:, None] >= i_offs[None, :]
    causal_lt = i_offs[:, None] > i_offs[None, :]
    decay = tl.where(causal_le, tl.exp(tl.where(causal_le, diff, 0.0)), 0.0)

    A = tl.where(causal_lt, A_acc * decay, 0.0)
    attn = (attn_acc * decay).to(tl.float16)

    mat_base = ((bh * n_chunks + c_idx) * C + i_offs[:, None]) * C + i_offs[None, :]
    tl.store(A_ptr + mat_base, A)
    tl.store(attn_ptr + mat_base, attn)


@triton.jit
def _invert_16x16_diag(A_ptr, base_offset, r0, c0):
    offs_i = tl.arange(0, 16)
    offs_j = tl.arange(0, 16)
    ptrs = A_ptr + base_offset + (r0 + offs_i[:, None]) * 64 + (c0 + offs_j[None, :])
    L = tl.load(ptrs)
    L = tl.where(offs_i[:, None] > offs_j[None, :], L, 0.0)
    R = -L
    for i in range(1, 16):
        row_l = tl.load(A_ptr + base_offset + (r0 + i) * 64 + (c0 + offs_j), mask=offs_j < i, other=0.0)
        row_r = -row_l - tl.sum(row_l[:, None] * R, axis=0)
        R = tl.where(offs_i[:, None] == i, row_r[None, :], R)
    eye = tl.where(offs_i[:, None] == offs_j[None, :], 1.0, 0.0)
    return R + eye


@triton.jit
def _solve_tril_64x64_kernel(A_ptr, T_ptr, n_chunks):
    c_idx = tl.program_id(0)
    bh = tl.program_id(1)
    base = (bh * n_chunks + c_idx) * 64 * 64

    T00 = _invert_16x16_diag(A_ptr, base, 0, 0).to(tl.float16)
    T11 = _invert_16x16_diag(A_ptr, base, 16, 16).to(tl.float16)
    T22 = _invert_16x16_diag(A_ptr, base, 32, 32).to(tl.float16)
    T33 = _invert_16x16_diag(A_ptr, base, 48, 48).to(tl.float16)

    o16_i = tl.arange(0, 16)
    o16_j = tl.arange(0, 16)

    A10 = tl.load(A_ptr + base + (16 + o16_i[:, None]) * 64 + o16_j[None, :]).to(tl.float16)
    A32 = tl.load(A_ptr + base + (48 + o16_i[:, None]) * 64 + (32 + o16_j[None, :])).to(tl.float16)

    T10 = (-tl.dot(T11, tl.dot(A10, T00).to(tl.float16))).to(tl.float16)
    T32 = (-tl.dot(T33, tl.dot(A32, T22).to(tl.float16))).to(tl.float16)

    A20 = tl.load(A_ptr + base + (32 + o16_i[:, None]) * 64 + o16_j[None, :]).to(tl.float16)
    A21 = tl.load(A_ptr + base + (32 + o16_i[:, None]) * 64 + (16 + o16_j[None, :])).to(tl.float16)
    A30 = tl.load(A_ptr + base + (48 + o16_i[:, None]) * 64 + o16_j[None, :]).to(tl.float16)
    A31 = tl.load(A_ptr + base + (48 + o16_i[:, None]) * 64 + (16 + o16_j[None, :])).to(tl.float16)

    M20 = (tl.dot(A20, T00) + tl.dot(A21, T10)).to(tl.float16)
    M21 = tl.dot(A21, T11).to(tl.float16)
    M30 = (tl.dot(A30, T00) + tl.dot(A31, T10)).to(tl.float16)
    M31 = tl.dot(A31, T11).to(tl.float16)

    T20 = (-tl.dot(T22, M20)).to(tl.float16)
    T21 = (-tl.dot(T22, M21)).to(tl.float16)
    T30 = (-(tl.dot(T32, M20) + tl.dot(T33, M30))).to(tl.float16)
    T31 = (-(tl.dot(T32, M21) + tl.dot(T33, M31))).to(tl.float16)

    z16 = tl.zeros([16, 16], dtype=tl.float16)
    tl.store(T_ptr + base + (0 + o16_i[:, None]) * 64 + (0 + o16_j[None, :]), T00)
    tl.store(T_ptr + base + (0 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]), z16)
    tl.store(T_ptr + base + (0 + o16_i[:, None]) * 64 + (32 + o16_j[None, :]), z16)
    tl.store(T_ptr + base + (0 + o16_i[:, None]) * 64 + (48 + o16_j[None, :]), z16)

    tl.store(T_ptr + base + (16 + o16_i[:, None]) * 64 + (0 + o16_j[None, :]), T10)
    tl.store(T_ptr + base + (16 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]), T11)
    tl.store(T_ptr + base + (16 + o16_i[:, None]) * 64 + (32 + o16_j[None, :]), z16)
    tl.store(T_ptr + base + (16 + o16_i[:, None]) * 64 + (48 + o16_j[None, :]), z16)

    tl.store(T_ptr + base + (32 + o16_i[:, None]) * 64 + (0 + o16_j[None, :]), T20)
    tl.store(T_ptr + base + (32 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]), T21)
    tl.store(T_ptr + base + (32 + o16_i[:, None]) * 64 + (32 + o16_j[None, :]), T22)
    tl.store(T_ptr + base + (32 + o16_i[:, None]) * 64 + (48 + o16_j[None, :]), z16)

    tl.store(T_ptr + base + (48 + o16_i[:, None]) * 64 + (0 + o16_j[None, :]), T30)
    tl.store(T_ptr + base + (48 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]), T31)
    tl.store(T_ptr + base + (48 + o16_i[:, None]) * 64 + (32 + o16_j[None, :]), T32)
    tl.store(T_ptr + base + (48 + o16_i[:, None]) * 64 + (48 + o16_j[None, :]), T33)


@triton.jit
def _chunk_state_fwd_kernel(
    u_ptr, w_ptr, qd_ptr, kd_ptr, attn_ptr, gc_last_ptr,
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

    # Split S [128, V_BLOCK] into two [64, V_BLOCK] halves to stay under register budget
    S0 = tl.zeros([64, V_BLOCK], dtype=tl.float32)
    S1 = tl.zeros([64, V_BLOCK], dtype=tl.float32)

    for c_idx in range(n_chunks):
        t_offs = c_idx * C + c_offs
        row_base = bh * T_pad + t_offs[:, None]

        u_i = tl.load(u_ptr + row_base * D + v_offs[None, :]).to(tl.float32)

        w0 = tl.load(w_ptr + row_base * D + k0_offs[None, :])
        w1 = tl.load(w_ptr + row_base * D + k1_offs[None, :])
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

    q_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    k_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    v_h = torch.empty((B, H, T_pad, D), device=qkv.device, dtype=torch.float16)
    g_f = torch.empty((B, H, T_pad), device=qkv.device, dtype=torch.float32)
    beta_f = torch.empty((B, H, T_pad), device=qkv.device, dtype=torch.float32)

    prepare_fn(qkv, a, b, A_log, dt_bias, q_h, k_h, v_h, g_f, beta_f, B, T, T_pad, H, D)

    A = torch.empty((B, H, n_chunks, CHUNK, CHUNK), device=qkv.device, dtype=torch.float32)
    attn = torch.empty((B, H, n_chunks, CHUNK, CHUNK), device=qkv.device, dtype=torch.float16)
    qd = torch.empty_like(q_h)
    kd = torch.empty_like(k_h)
    vb = torch.empty_like(v_h)
    kbe = torch.empty_like(k_h)
    gc_last = torch.empty((B, H, n_chunks), device=qkv.device, dtype=torch.float32)

    _chunk_prep_attn_kernel[(n_chunks, BH)](
        q_h, k_h, v_h, g_f, beta_f,
        A, attn, qd, kd, vb, kbe, gc_last,
        T_pad, n_chunks, D=D, C=CHUNK, K_BLK=64, num_warps=4,
    )

    T_inv = torch.empty((B, H, n_chunks, CHUNK, CHUNK), device=qkv.device, dtype=torch.float16)
    _solve_tril_64x64_kernel[(n_chunks, BH)](A, T_inv, n_chunks, num_warps=4)

    T_flat = T_inv.view(BH * n_chunks, CHUNK, CHUNK)
    u = torch.bmm(T_flat, vb.view(BH * n_chunks, CHUNK, D)).view(B, H, T_pad, D)
    w = torch.bmm(T_flat, kbe.view(BH * n_chunks, CHUNK, D)).view(B, H, T_pad, D)

    o_out = torch.empty((B, T, H, D), device=qkv.device, dtype=qkv.dtype)
    state_out = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32)
    V_BLOCK = 32
    _chunk_state_fwd_kernel[(D // V_BLOCK, BH)](
        u, w, qd, kd, attn, gc_last,
        o_out, state_out,
        T, T_pad, n_chunks, H, D=D, V_BLOCK=V_BLOCK, C=CHUNK, num_warps=4,
    )
    return o_out, state_out
