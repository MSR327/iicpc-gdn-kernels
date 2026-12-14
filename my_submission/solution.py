"""Track B submission: CUDA C++ kernels for gated_rmsnorm, conv1d_decode, conv1d_prefill, and gdn_decode.

gdn_prefill currently delegates to reference.gdn_prefill (Phase 4 target).
"""
import ctypes
import os

import torch

from gdnbench import reference
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.slots import Slots
from gdn_prefill_triton import gdn_prefill_triton
from backbone_opt import FastBackbone

_CU_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cu")
_lib = load_cuda([_CU_PATH], name="iicpc_gdn_kernels")

_lib.gated_rmsnorm_launch.restype = ctypes.c_int
_lib.conv1d_decode_launch.restype = ctypes.c_int
_lib.conv1d_prefill_launch.restype = ctypes.c_int
_lib.gdn_decode_launch.restype = ctypes.c_int
_lib.prepare_gdn_prefill_launch.restype = ctypes.c_int
_lib.rmsnorm_zc_launch.restype = ctypes.c_int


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


def _prepare_gdn_prefill(qkv, a, b, A_log, dt_bias, q_h, k_h, v_h, g_f, beta_f, B, T, T_pad, H, D):
    err = _lib.prepare_gdn_prefill_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias),
        ptr(q_h), ptr(k_h), ptr(v_h), ptr(g_f), ptr(beta_f),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(T_pad),
        ctypes.c_int(H), ctypes.c_int(D), stream(),
    )
    if err:
        raise RuntimeError(f"prepare_gdn_prefill CUDA error {err}")


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return gdn_prefill_triton(qkv, a, b, A_log, dt_bias, _prepare_gdn_prefill)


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


class Backbone(FastBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, rmsnorm_fn=_rmsnorm_zc)
        self.set_slots(Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
