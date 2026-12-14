"""Chunkwise-parallel Gated DeltaNet prefill in Triton (Turing FP16 tensor cores + FP32 accumulation)."""
import torch
import triton
import triton.language as tl

CHUNK = 64


@triton.jit
def _chunk_prep_attn_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    A_ptr, attn_ptr, qd_ptr, kd_ptr, vb_ptr, kbe_ptr, gc_last_ptr,
    T_pad, n_chunks,
    D: tl.constexpr, C: tl.constexpr,
):
    c_idx = tl.program_id(0)
    bh = tl.program_id(1)

    t_offs = c_idx * C + tl.arange(0, C)
    d_offs = tl.arange(0, D)
    i_offs = tl.arange(0, C)

    gb_base = bh * T_pad + t_offs
    g_val = tl.load(g_ptr + gb_base)
    beta_val = tl.load(beta_ptr + gb_base)
    gc = tl.cumsum(g_val, axis=0)

    # Store gc_last = gc[C-1]
    gc_last = tl.sum(tl.where(i_offs == C - 1, gc, 0.0), axis=0)
    tl.store(gc_last_ptr + bh * n_chunks + c_idx, gc_last)

    # Load q, k, v [C, D] fp16
    qkv_base = (bh * T_pad + t_offs[:, None]) * D + d_offs[None, :]
    q = tl.load(q_ptr + qkv_base)
    k = tl.load(k_ptr + qkv_base)
    v = tl.load(v_ptr + qkv_base)

    # Decayed qd, kd and scaled vb, kbe
    exp_gc = tl.exp(gc)
    exp_gc_diff = tl.exp(gc_last - gc)
    qd = (q.to(tl.float32) * exp_gc[:, None]).to(tl.float16)
    kd = (k.to(tl.float32) * exp_gc_diff[:, None]).to(tl.float16)
    vb = (v.to(tl.float32) * beta_val[:, None]).to(tl.float16)
    kbe = (k.to(tl.float32) * (beta_val * exp_gc)[:, None]).to(tl.float16)

    tl.store(qd_ptr + qkv_base, qd)
    tl.store(kd_ptr + qkv_base, kd)
    tl.store(vb_ptr + qkv_base, vb)
    tl.store(kbe_ptr + qkv_base, kbe)

    # Decay matrix [C, C]
    diff = gc[:, None] - gc[None, :]
    causal_le = i_offs[:, None] >= i_offs[None, :]
    causal_lt = i_offs[:, None] > i_offs[None, :]
    decay = tl.where(causal_le, tl.exp(tl.where(causal_le, diff, 0.0)), 0.0)

    # A = (k * beta) @ k^T * decay (strictly lower triangular)
    kb = (k.to(tl.float32) * beta_val[:, None]).to(tl.float16)
    A = tl.dot(kb, tl.trans(k)) * decay
    A = tl.where(causal_lt, A, 0.0)

    # attn = (q @ k^T) * decay (lower triangular)
    attn = (tl.dot(q, tl.trans(k)) * decay).to(tl.float16)

    mat_base = ((bh * n_chunks + c_idx) * C + i_offs[:, None]) * C + i_offs[None, :]
    tl.store(A_ptr + mat_base, A)
    tl.store(attn_ptr + mat_base, attn)


@triton.jit
def _invert_16x16_diag(A_ptr, base_offset, r0, c0):
    offs_i = tl.arange(0, 16)
    offs_j = tl.arange(0, 16)
    # Load 16x16 block at (r0, c0)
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
def _solve_tril_and_uw_kernel(
    A_ptr, vb_ptr, kbe_ptr, u_ptr, w_ptr,
    T_pad, n_chunks,
    D: tl.constexpr,
):
    c_idx = tl.program_id(0)
    bh = tl.program_id(1)
    base_A = (bh * n_chunks + c_idx) * 64 * 64

    # 1. Invert four 16x16 diagonal blocks in fp32
    T00 = _invert_16x16_diag(A_ptr, base_A, 0, 0)
    T11 = _invert_16x16_diag(A_ptr, base_A, 16, 16)
    T22 = _invert_16x16_diag(A_ptr, base_A, 32, 32)
    T33 = _invert_16x16_diag(A_ptr, base_A, 48, 48)

    o16_i = tl.arange(0, 16)
    o16_j = tl.arange(0, 16)
    A10 = tl.load(A_ptr + base_A + (16 + o16_i[:, None]) * 64 + o16_j[None, :])
    A32 = tl.load(A_ptr + base_A + (48 + o16_i[:, None]) * 64 + (32 + o16_j[None, :]))

    # 2. Merge 16x16 -> 32x32
    T10 = -tl.dot(T11.to(tl.float16), tl.dot(A10.to(tl.float16), T00.to(tl.float16)).to(tl.float16))
    T32 = -tl.dot(T33.to(tl.float16), tl.dot(A32.to(tl.float16), T22.to(tl.float16)).to(tl.float16))

    # Assemble 32x32 T01 and T23 in registers via 16x16 blocks of A_23_01
    A20 = tl.load(A_ptr + base_A + (32 + o16_i[:, None]) * 64 + o16_j[None, :])
    A21 = tl.load(A_ptr + base_A + (32 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]))
    A30 = tl.load(A_ptr + base_A + (48 + o16_i[:, None]) * 64 + o16_j[None, :])
    A31 = tl.load(A_ptr + base_A + (48 + o16_i[:, None]) * 64 + (16 + o16_j[None, :]))

    # M20 = A20 @ T00 + A21 @ T10 ; M21 = A21 @ T11
    M20 = (tl.dot(A20.to(tl.float16), T00.to(tl.float16)) + tl.dot(A21.to(tl.float16), T10.to(tl.float16))).to(tl.float16)
    M21 = tl.dot(A21.to(tl.float16), T11.to(tl.float16)).to(tl.float16)
    M30 = (tl.dot(A30.to(tl.float16), T00.to(tl.float16)) + tl.dot(A31.to(tl.float16), T10.to(tl.float16))).to(tl.float16)
    M31 = tl.dot(A31.to(tl.float16), T11.to(tl.float16)).to(tl.float16)

    T20 = -tl.dot(T22.to(tl.float16), M20)
    T21 = -tl.dot(T22.to(tl.float16), M21)
    T30 = -(tl.dot(T32.to(tl.float16), M20) + tl.dot(T33.to(tl.float16), M30))
    T31 = -(tl.dot(T32.to(tl.float16), M21) + tl.dot(T33.to(tl.float16), M31))

    # 3. Compute u = T @ vb and w = T @ kbe in 16-row x 128-col blocks
    d_offs = tl.arange(0, D)
    base_vec = bh * T_pad + c_idx * 64

    vb0 = tl.load(vb_ptr + (base_vec + o16_i[:, None]) * D + d_offs[None, :])
    vb1 = tl.load(vb_ptr + (base_vec + 16 + o16_i[:, None]) * D + d_offs[None, :])
    vb2 = tl.load(vb_ptr + (base_vec + 32 + o16_i[:, None]) * D + d_offs[None, :])
    vb3 = tl.load(vb_ptr + (base_vec + 48 + o16_i[:, None]) * D + d_offs[None, :])

    u0 = tl.dot(T00.to(tl.float16), vb0)
    u1 = tl.dot(T10.to(tl.float16), vb0) + tl.dot(T11.to(tl.float16), vb1)
    u2 = tl.dot(T20.to(tl.float16), vb0) + tl.dot(T21.to(tl.float16), vb1) + tl.dot(T22.to(tl.float16), vb2)
    u3 = tl.dot(T30.to(tl.float16), vb0) + tl.dot(T31.to(tl.float16), vb1) + tl.dot(T32.to(tl.float16), vb2) + tl.dot(T33.to(tl.float16), vb3)

    tl.store(u_ptr + (base_vec + o16_i[:, None]) * D + d_offs[None, :], u0.to(tl.float16))
    tl.store(u_ptr + (base_vec + 16 + o16_i[:, None]) * D + d_offs[None, :], u1.to(tl.float16))
    tl.store(u_ptr + (base_vec + 32 + o16_i[:, None]) * D + d_offs[None, :], u2.to(tl.float16))
    tl.store(u_ptr + (base_vec + 48 + o16_i[:, None]) * D + d_offs[None, :], u3.to(tl.float16))

    kb0 = tl.load(kbe_ptr + (base_vec + o16_i[:, None]) * D + d_offs[None, :])
    kb1 = tl.load(kbe_ptr + (base_vec + 16 + o16_i[:, None]) * D + d_offs[None, :])
    kb2 = tl.load(kbe_ptr + (base_vec + 32 + o16_i[:, None]) * D + d_offs[None, :])
    kb3 = tl.load(kbe_ptr + (base_vec + 48 + o16_i[:, None]) * D + d_offs[None, :])

    w0 = tl.dot(T00.to(tl.float16), kb0)
    w1 = tl.dot(T10.to(tl.float16), kb0) + tl.dot(T11.to(tl.float16), kb1)
    w2 = tl.dot(T20.to(tl.float16), kb0) + tl.dot(T21.to(tl.float16), kb1) + tl.dot(T22.to(tl.float16), kb2)
    w3 = tl.dot(T30.to(tl.float16), kb0) + tl.dot(T31.to(tl.float16), kb1) + tl.dot(T32.to(tl.float16), kb2) + tl.dot(T33.to(tl.float16), kb3)

    tl.store(w_ptr + (base_vec + o16_i[:, None]) * D + d_offs[None, :], w0.to(tl.float16))
    tl.store(w_ptr + (base_vec + 16 + o16_i[:, None]) * D + d_offs[None, :], w1.to(tl.float16))
    tl.store(w_ptr + (base_vec + 32 + o16_i[:, None]) * D + d_offs[None, :], w2.to(tl.float16))
    tl.store(w_ptr + (base_vec + 48 + o16_i[:, None]) * D + d_offs[None, :], w3.to(tl.float16))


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
    k_offs = tl.arange(0, D)
    c_offs = tl.arange(0, C)

    S = tl.zeros([D, V_BLOCK], dtype=tl.float32)

    for c_idx in range(n_chunks):
        t_offs = c_idx * C + c_offs
        row_base = bh * T_pad + t_offs[:, None]

        u_i = tl.load(u_ptr + row_base * D + v_offs[None, :]).to(tl.float32)
        w_i = tl.load(w_ptr + row_base * D + k_offs[None, :])
        qd_i = tl.load(qd_ptr + row_base * D + k_offs[None, :])
        kd_i = tl.load(kd_ptr + row_base * D + k_offs[None, :])
        attn_i = tl.load(attn_ptr + ((bh * n_chunks + c_idx) * C + c_offs[:, None]) * C + c_offs[None, :])
        cd_i = tl.exp(tl.load(gc_last_ptr + bh * n_chunks + c_idx))

        S_h = S.to(tl.float16)
        vn = u_i - tl.dot(w_i, S_h)
        vn_h = vn.to(tl.float16)
        o_i = tl.dot(qd_i, S_h) + tl.dot(attn_i, vn_h)

        # Store o_out [B, T, H, D] bf16
        o_ptrs = o_ptr + (((b * T + t_offs[:, None]) * H + h) * D + v_offs[None, :])
        tl.store(o_ptrs, o_i.to(tl.bfloat16), mask=t_offs[:, None] < T)

        S = S * cd_i + tl.dot(tl.trans(kd_i), vn_h)

    # Store final state [B, H, D, D] fp32
    s_ptrs = state_ptr + (bh * D + k_offs[:, None]) * D + v_offs[None, :]
    tl.store(s_ptrs, S)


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
        T_pad, n_chunks, D=D, C=CHUNK, num_warps=4,
    )

    u = torch.empty_like(v_h)
    w = torch.empty_like(k_h)
    _solve_tril_and_uw_kernel[(n_chunks, BH)](
        A, vb, kbe, u, w,
        T_pad, n_chunks, D=D, num_warps=4,
    )

    o_out = torch.empty((B, T, H, D), device=qkv.device, dtype=qkv.dtype)
    state_out = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32)
    V_BLOCK = 64
    _chunk_state_fwd_kernel[(D // V_BLOCK, BH)](
        u, w, qd, kd, attn, gc_last,
        o_out, state_out,
        T, T_pad, n_chunks, H, D=D, V_BLOCK=V_BLOCK, C=CHUNK, num_warps=4,
    )
    return o_out, state_out
