"""Track B submission: custom CUDA C++ kernels for all 5 GDN slots + fused fp16/W8A16 FastBackbone."""
import ctypes
import os

import torch

from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.slots import Slots
from gdn_prefill import gdn_prefill_cuda, gdn_prefill_qzba_fp16_cuda
from backbone_opt import FastBackbone

_CU_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cu")
_lib = load_cuda([_CU_PATH], name="iicpc_gdn_kernels")

_lib.gated_rmsnorm_launch.restype = ctypes.c_int
_lib.conv1d_decode_launch.restype = ctypes.c_int
_lib.conv1d_prefill_launch.restype = ctypes.c_int
_lib.gdn_decode_launch.restype = ctypes.c_int
_lib.rmsnorm_zc_launch.restype = ctypes.c_int
_lib.tri_inv_64_launch.restype = ctypes.c_int
_lib.chunk_fwd_h_wmma_launch.restype = ctypes.c_int
_lib.fused_prep_decay_64_launch.restype = ctypes.c_int
_lib.causal_decay_fp16_launch.restype = ctypes.c_int
_lib.cast_transpose_o_launch.restype = ctypes.c_int
_lib.swiglu_fp16_launch.restype = ctypes.c_int
_lib.rmsnorm_zc_fp16_launch.restype = ctypes.c_int
_lib.add_rmsnorm_zc_fp16_launch.restype = ctypes.c_int
_lib.split_qzba_prefill_launch.restype = ctypes.c_int
_lib.gdn_decode_step_fp16_launch.restype = ctypes.c_int
_lib.gqa_flash_decode_launch.restype = ctypes.c_int
_lib.w8a16_linear_g128_launch.restype = ctypes.c_int
_lib.fused_prep_decay_64_qzba_launch.restype = ctypes.c_int
_lib.conv1d_prefill_qzba_fp16_launch.restype = ctypes.c_int
_lib.cast_transpose_gated_rmsnorm_fp16_launch.restype = ctypes.c_int
_lib.fused_kkt_tri_inv_64_launch.restype = ctypes.c_int
_lib.fused_causal_qk_64_launch.restype = ctypes.c_int

_SPLITK_BUFS = {}


def _get_splitk_buf(device, need_elems):
    buf = _SPLITK_BUFS.get(device)
    if buf is None or buf.numel() < need_elems:
        buf = torch.empty(max(need_elems, 4 * 64 * 2048), device=device, dtype=torch.float32)
        _SPLITK_BUFS[device] = buf
    return buf


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    K = weight.shape[1]
    assert K == 4 and x.is_contiguous() and weight.is_contiguous()
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, K), device=x.device, dtype=x.dtype)
    err = _lib.conv1d_prefill_launch(
        ptr(x), ptr(weight), ptr(y), ptr(conv_state),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), stream(),
    )
    if err:
        raise RuntimeError(f"conv1d_prefill CUDA error {err}")
    return y, conv_state


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B, C = x.shape
    assert conv_state.shape[2] == 4 and x.is_contiguous() and conv_state.is_contiguous() and weight.is_contiguous()
    y = torch.empty_like(x)
    err = _lib.conv1d_decode_launch(
        ptr(x), ptr(conv_state), ptr(weight), ptr(y),
        ctypes.c_int(B), ctypes.c_int(C), stream(),
    )
    if err:
        raise RuntimeError(f"conv1d_decode CUDA error {err}")
    return y


def _tri_inv_64(A_raw, gc, A_inv, N):
    err = _lib.tri_inv_64_launch(
        ptr(A_raw), ptr(gc), ptr(A_inv), ctypes.c_int(N), stream(),
    )
    if err:
        raise RuntimeError(f"tri_inv_64 CUDA error {err}")


def _fused_kkt_tri_inv_64(k_h, beta_all, gc, A_inv, N):
    err = _lib.fused_kkt_tri_inv_64_launch(
        ptr(k_h), ptr(beta_all), ptr(gc), ptr(A_inv), ctypes.c_int(N), stream(),
    )
    if err:
        raise RuntimeError(f"fused_kkt_tri_inv_64 CUDA error {err}")


def _fused_causal_qk_64(q_h, k_h, gc_all, attn, N):
    err = _lib.fused_causal_qk_64_launch(
        ptr(q_h), ptr(k_h), ptr(gc_all), ptr(attn), ctypes.c_int(N), stream(),
    )
    if err:
        raise RuntimeError(f"fused_causal_qk_64 CUDA error {err}")


def _chunk_fwd_h_wmma(uw, k_h, gc_all, gc_last, h_all, vn, state_out, BH, T_pad, n_chunks):
    err = _lib.chunk_fwd_h_wmma_launch(
        ptr(uw), ptr(k_h), ptr(gc_all), ptr(gc_last), ptr(h_all), ptr(vn), ptr(state_out),
        ctypes.c_int(BH), ctypes.c_int(T_pad), ctypes.c_int(n_chunks), stream(),
    )
    if err:
        raise RuntimeError(f"chunk_fwd_h_wmma CUDA error {err}")


def _fused_prep_decay_64(qkv, a, b, A_log, dt_bias, q_h, k_h, qd, rhs, beta_all, gc_all, gc_last, B, T, T_pad, n_chunks, H, D):
    err = _lib.fused_prep_decay_64_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias),
        ptr(q_h), ptr(k_h), ptr(qd), ptr(rhs), ptr(beta_all), ptr(gc_all), ptr(gc_last),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(T_pad),
        ctypes.c_int(n_chunks), ctypes.c_int(H), ctypes.c_int(D), stream(),
    )
    if err:
        raise RuntimeError(f"fused_prep_decay_64 CUDA error {err}")


def _causal_decay_fp16(qk_raw, gc_all, attn, N):
    err = _lib.causal_decay_fp16_launch(
        ptr(qk_raw), ptr(gc_all), ptr(attn), ctypes.c_int(N), stream(),
    )
    if err:
        raise RuntimeError(f"causal_decay_fp16 CUDA error {err}")


def _fused_prep_decay_64_qzba(
    qkv, qzba, qzba_stride, b_off, a_off, A_log, dt_bias,
    q_h, k_h, qd, rhs, beta_all, gc_all, gc_last, B, T, T_pad, n_chunks, H, D,
):
    err = _lib.fused_prep_decay_64_qzba_launch(
        ptr(qkv), ptr(qzba), ctypes.c_int(qzba_stride), ctypes.c_int(b_off), ctypes.c_int(a_off),
        ptr(A_log), ptr(dt_bias),
        ptr(q_h), ptr(k_h), ptr(qd), ptr(rhs), ptr(beta_all), ptr(gc_all), ptr(gc_last),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(T_pad),
        ctypes.c_int(n_chunks), ctypes.c_int(H), ctypes.c_int(D), stream(),
    )
    if err:
        raise RuntimeError(f"fused_prep_decay_64_qzba CUDA error {err}")


def _cast_transpose_gated_rmsnorm_fp16(o_h, qzba, norm_w, y_out, B, T, T_pad, H, qzba_stride, z_off, eps):
    err = _lib.cast_transpose_gated_rmsnorm_fp16_launch(
        ptr(o_h), ptr(qzba), ptr(norm_w), ptr(y_out),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(T_pad), ctypes.c_int(H),
        ctypes.c_int(qzba_stride), ctypes.c_int(z_off), ctypes.c_float(eps), stream(),
    )
    if err:
        raise RuntimeError(f"cast_transpose_gated_rmsnorm_fp16 CUDA error {err}")


def _cast_transpose_o(o_h, o_out, B, T, T_pad, H, D):
    err = _lib.cast_transpose_o_launch(
        ptr(o_h), ptr(o_out), ctypes.c_int(B), ctypes.c_int(T),
        ctypes.c_int(T_pad), ctypes.c_int(H), ctypes.c_int(D), stream(),
    )
    if err:
        raise RuntimeError(f"cast_transpose_o CUDA error {err}")


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return gdn_prefill_cuda(
        qkv, a, b, A_log, dt_bias,
        _fused_prep_decay_64, _fused_kkt_tri_inv_64, _chunk_fwd_h_wmma, _fused_causal_qk_64, _cast_transpose_o,
    )


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    B, C = qkv.shape
    H = A_log.shape[0]
    D = C // (3 * H)
    assert D == 128 and qkv.is_contiguous() and a.is_contiguous() and b.is_contiguous() and state.is_contiguous()
    out = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)
    err = _lib.gdn_decode_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(out),
        ctypes.c_int(B), ctypes.c_int(H), ctypes.c_int(D), stream(),
    )
    if err:
        raise RuntimeError(f"gdn_decode CUDA error {err}")
    return out


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    assert x.shape[-1] == 128 and x.is_contiguous() and z.is_contiguous() and weight.is_contiguous()
    y = torch.empty_like(x)
    err = _lib.gated_rmsnorm_launch(
        ptr(x), ptr(z), ptr(weight), ptr(y),
        ctypes.c_int(x.shape[0]), ctypes.c_float(eps), stream(),
    )
    if err:
        raise RuntimeError(f"gated_rmsnorm CUDA error {err}")
    return y


def _rmsnorm_zc(x, weight, eps):
    D = x.shape[-1]
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    n_rows = x_c.numel() // D
    err = _lib.rmsnorm_zc_launch(
        ptr(x_c), ptr(weight), ptr(y),
        ctypes.c_int(n_rows), ctypes.c_int(D), ctypes.c_float(eps), stream(),
    )
    if err:
        raise RuntimeError(f"rmsnorm_zc CUDA error {err}")
    return y


class _FastOps:
    @staticmethod
    def swiglu_fp16(gu, inter):
        x = gu.contiguous()
        n_rows = x.numel() // (2 * inter)
        out = torch.empty((*x.shape[:-1], inter), device=x.device, dtype=torch.float16)
        err = _lib.swiglu_fp16_launch(ptr(x), ptr(out), ctypes.c_int(n_rows), ctypes.c_int(inter), stream())
        if err:
            raise RuntimeError(f"swiglu_fp16 CUDA error {err}")
        return out

    @staticmethod
    def rmsnorm_zc_fp16(x, weight, eps):
        D = x.shape[-1]
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n_rows = x_c.numel() // D
        err = _lib.rmsnorm_zc_fp16_launch(
            ptr(x_c), ptr(weight), ptr(y), ctypes.c_int(n_rows), ctypes.c_int(D), ctypes.c_float(eps), stream()
        )
        if err:
            raise RuntimeError(f"rmsnorm_zc_fp16 CUDA error {err}")
        return y

    @staticmethod
    def add_rmsnorm_zc_fp16(h, dx, weight, eps):
        n_rows = h.numel() // 1024
        y = torch.empty_like(h)
        err = _lib.add_rmsnorm_zc_fp16_launch(
            ptr(h), ptr(dx), ptr(weight), ptr(y), ctypes.c_int(n_rows), ctypes.c_float(eps), stream()
        )
        if err:
            raise RuntimeError(f"add_rmsnorm_zc_fp16 CUDA error {err}")
        return y

    @staticmethod
    def conv1d_prefill_qzba_fp16(qzba, weight, B, T, C, Z_dim, H):
        qzba_stride = C + Z_dim + 2 * H
        qkv = torch.empty((B, T, C), device=qzba.device, dtype=torch.bfloat16)
        conv_state = torch.empty((B, C, 4), device=qzba.device, dtype=torch.bfloat16)
        err = _lib.conv1d_prefill_qzba_fp16_launch(
            ptr(qzba), ptr(weight), ptr(qkv), ptr(conv_state),
            ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), ctypes.c_int(qzba_stride), stream(),
        )
        if err:
            raise RuntimeError(f"conv1d_prefill_qzba_fp16 CUDA error {err}")
        return qkv, conv_state

    @staticmethod
    def gdn_prefill_qzba_fp16(qkv, qzba, A_log, dt_bias, norm_w, B, T, C, Z_dim, H, eps):
        return gdn_prefill_qzba_fp16_cuda(
            qkv, qzba, A_log, dt_bias, norm_w, C, Z_dim, H, eps,
            _fused_prep_decay_64_qzba, _fused_kkt_tri_inv_64, _chunk_fwd_h_wmma,
            _fused_causal_qk_64, _cast_transpose_gated_rmsnorm_fp16,
        )

    @staticmethod
    def split_qzba_prefill(qzba, B, T, C, Z_dim, H):
        N_tok = B * T
        qkv = torch.empty((B, T, C), device=qzba.device, dtype=torch.bfloat16)
        z = torch.empty((N_tok * H, Z_dim // H), device=qzba.device, dtype=torch.bfloat16)
        b = torch.empty((B, T, H), device=qzba.device, dtype=torch.bfloat16)
        a = torch.empty((B, T, H), device=qzba.device, dtype=torch.bfloat16)
        err = _lib.split_qzba_prefill_launch(
            ptr(qzba), ptr(qkv), ptr(z), ptr(b), ptr(a),
            ctypes.c_int(N_tok), ctypes.c_int(C), ctypes.c_int(Z_dim), ctypes.c_int(H), stream(),
        )
        if err:
            raise RuntimeError(f"split_qzba_prefill CUDA error {err}")
        return qkv, z, b, a

    @staticmethod
    def gdn_decode_step_fp16(
        qzba, conv_state, conv_w, q1_buf, A_log, dt_bias, ssm_state, o_buf, norm_w, y_buf,
        B, C, H, D, qzba_stride, z_off, b_off, a_off, eps
    ):
        err = _lib.gdn_decode_step_fp16_launch(
            ptr(qzba), ptr(conv_state), ptr(conv_w), ptr(q1_buf), ptr(A_log), ptr(dt_bias),
            ptr(ssm_state), ptr(o_buf), ptr(norm_w), ptr(y_buf),
            ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(H), ctypes.c_int(D),
            ctypes.c_int(qzba_stride), ctypes.c_int(z_off), ctypes.c_int(b_off), ctypes.c_int(a_off),
            ctypes.c_float(eps), stream(),
        )
        if err:
            raise RuntimeError(f"gdn_decode_step_fp16 CUDA error {err}")

    @staticmethod
    def gqa_flash_decode(
        qkv, q_norm, k_norm, cos_table, sin_table, pos_tensor,
        q_buf, k_cache, v_cache, partial_m, partial_l, partial_o, out,
        B, max_len, n_splits, eps, scale
    ):
        err = _lib.gqa_flash_decode_launch(
            ptr(qkv), ptr(q_norm), ptr(k_norm), ptr(cos_table), ptr(sin_table), ptr(pos_tensor),
            ptr(q_buf), ptr(k_cache), ptr(v_cache), ptr(partial_m), ptr(partial_l), ptr(partial_o), ptr(out),
            ctypes.c_int(B), ctypes.c_int(max_len), ctypes.c_int(n_splits),
            ctypes.c_float(eps), ctypes.c_float(scale), stream(),
        )
        if err:
            raise RuntimeError(f"gqa_flash_decode CUDA error {err}")

    @staticmethod
    def w8a16_linear_g128(x, W_q, scales):
        x_c = x.contiguous()
        N = W_q.shape[0]
        out_shape = (*x_c.shape[:-1], N)
        K = x_c.shape[-1]
        B = x_c.numel() // K
        out = torch.empty(out_shape, device=x_c.device, dtype=torch.float16)
        if 4 < B <= 64 and N <= 2048 and K >= 1024:
            splitk_ptr = ptr(_get_splitk_buf(x_c.device, 4 * B * N))
        else:
            splitk_ptr = ctypes.c_void_p(0)
        err = _lib.w8a16_linear_g128_launch(
            ptr(x_c), ptr(W_q), ptr(scales), ptr(out), splitk_ptr,
            ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(K), stream(),
        )
        if err:
            raise RuntimeError(f"w8a16_linear_g128 CUDA error {err}")
        return out


class Backbone(FastBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, rmsnorm_fn=_rmsnorm_zc, ops=_FastOps)
        self.set_slots(Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
