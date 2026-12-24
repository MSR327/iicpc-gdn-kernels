#!/usr/bin/env python3
"""Per-stage profiler for gdn_prefill, gdn_decode, conv1d, gated_rmsnorm, and FastBackbone on sm_89."""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F

from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.kernel_bench import LayerParams, make_inputs
from gdnbench.weights import load_weights


def time_ms(fn, warmup=5, reps=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]


def profile_gdn_prefill(sub_mod, P, B, T):
    qkv, a, b, A_log, dt_bias = make_inputs("gdn_prefill", (B, T), P, seed=100)
    H = A_log.shape[0]
    D = qkv.shape[-1] // (3 * H)
    CHUNK = 64
    n_chunks = (T + CHUNK - 1) // CHUNK
    T_pad = n_chunks * CHUNK
    BH = B * H
    N = BH * n_chunks

    q_h = torch.empty((B, H, T_pad, D), device="cuda", dtype=torch.float16)
    k_h = torch.empty_like(q_h)
    qd = torch.empty_like(q_h)
    beta_all = torch.empty((N, CHUNK), device="cuda", dtype=torch.float32)
    rhs = torch.empty((N, CHUNK, 2 * D), device="cuda", dtype=torch.float16)
    gc_all = torch.empty((N, CHUNK), device="cuda", dtype=torch.float32)
    gc_last = torch.empty((BH, n_chunks), device="cuda", dtype=torch.float32)
    A_inv = torch.empty((N, CHUNK, CHUNK), device="cuda", dtype=torch.float16)
    h_all = torch.empty((N, D, D), device="cuda", dtype=torch.float16)
    vn = torch.empty((N, CHUNK, D), device="cuda", dtype=torch.float16)
    state_out = torch.empty((B, H, D, D), device="cuda", dtype=torch.float32)
    attn = torch.empty((N, CHUNK, CHUNK), device="cuda", dtype=torch.float16)
    o_out = torch.empty((B, T, H, D), device="cuda", dtype=qkv.dtype)

    uw = torch.empty((N, CHUNK, 2 * D), device="cuda", dtype=torch.float16)
    o_h = torch.empty((N, CHUNK, D), device="cuda", dtype=torch.float16)

    t_prep = time_ms(lambda: sub_mod._fused_prep_decay_64(
        qkv, a, b, A_log, dt_bias, q_h, k_h, qd, rhs, beta_all, gc_all, gc_last, B, T, T_pad, n_chunks, H, D
    ))
    t_inv = time_ms(lambda: sub_mod._fused_kkt_tri_inv_64(k_h, beta_all, gc_all, A_inv, N))
    t_uw = time_ms(lambda: torch.bmm(A_inv, rhs, out=uw))
    t_h = time_ms(lambda: sub_mod._chunk_fwd_h_wmma(uw, k_h, gc_all, gc_last, h_all, vn, state_out, BH, T_pad, n_chunks))
    t_qk = time_ms(lambda: sub_mod._fused_causal_qk_64(q_h, k_h, gc_all, attn, N))
    t_o1 = time_ms(lambda: torch.bmm(qd.view(N, CHUNK, D), h_all, out=o_h))
    t_o2 = time_ms(lambda: o_h.baddbmm_(attn, vn))
    t_cast = time_ms(lambda: sub_mod._cast_transpose_o(o_h, o_out, B, T, T_pad, H, D))
    t_tot = time_ms(lambda: sub_mod.gdn_prefill(qkv, a, b, A_log, dt_bias))

    # Also test old cuBLAS A_raw + tri_inv_64 + qk_raw + causal_decay for comparison
    A_raw = torch.empty((N, CHUNK, CHUNK), device="cuda", dtype=torch.float16)
    t_bmm_kkt = time_ms(lambda: torch.bmm(k_h.view(N, CHUNK, D), k_h.view(N, CHUNK, D).transpose(1, 2), out=A_raw))
    t_tri_only = time_ms(lambda: sub_mod._tri_inv_64(A_raw, gc_all, A_inv, N))
    t_bmm_qk = time_ms(lambda: torch.bmm(q_h.view(N, CHUNK, D), k_h.view(N, CHUNK, D).transpose(1, 2), out=A_raw))
    t_cdec = time_ms(lambda: sub_mod._causal_decay_fp16(A_raw, gc_all, attn, N))

    return {
        "shape": f"{B}x{T}", "N": N, "BH": BH, "n_chunks": n_chunks,
        "total_ms": round(t_tot, 4),
        "sum_stages_ms": round(t_prep + t_inv + t_uw + t_h + t_qk + t_o1 + t_o2 + t_cast, 4),
        "prep": round(t_prep, 4),
        "fused_kkt_inv": round(t_inv, 4),
        "bmm_uw": round(t_uw, 4),
        "chunk_fwd_h": round(t_h, 4),
        "fused_causal_qk": round(t_qk, 4),
        "bmm_o_inter": round(t_o1, 4),
        "baddbmm_o_intra": round(t_o2, 4),
        "cast_o": round(t_cast, 4),
        "alt_bmm_kkt": round(t_bmm_kkt, 4),
        "alt_tri_only": round(t_tri_only, 4),
        "alt_bmm_qk": round(t_bmm_qk, 4),
        "alt_cdec": round(t_cdec, 4),
    }


def profile_bandwidth(sub, P):
    res = {}
    for B in [64, 512]:
        args = make_inputs("gdn_decode", B, P, seed=1)
        t = time_ms(lambda: sub.slots.gdn_decode(*args))
        state_bytes = B * P.H * P.D * P.D * 4 * 2  # read + write
        res[f"gdn_decode_{B}"] = {"ms": round(t, 4), "gbps_state_rw": round(state_bytes / (t * 1e6), 1)}
    for B in [64, 512]:
        args = make_inputs("conv1d_decode", B, P, seed=1)
        t = time_ms(lambda: sub.slots.conv1d_decode(*args))
        # state R+W + x R + y W (bf16)
        b = B * P.C * (4 * 2 * 2 + 2 * 2)
        res[f"conv1d_decode_{B}"] = {"ms": round(t, 4), "gbps": round(b / (t * 1e6), 1)}
    for B, T in [(64, 512), (1, 16384)]:
        args = make_inputs("conv1d_prefill", (B, T), P, seed=1)
        t = time_ms(lambda: sub.slots.conv1d_prefill(*args))
        b = B * T * P.C * 2 * 2
        res[f"conv1d_prefill_{B}x{T}"] = {"ms": round(t, 4), "gbps": round(b / (t * 1e6), 1)}
    for N in [1024, 1048576]:
        args = make_inputs("gated_rmsnorm", N, P, seed=1)
        t = time_ms(lambda: sub.slots.gated_rmsnorm(*args))
        b = N * 128 * 3 * 2
        res[f"gated_rmsnorm_{N}"] = {"ms": round(t, 4), "gbps": round(b / (t * 1e6), 1)}
    return res


def profile_backbone_ops(mine):
    res = {}
    d = mine.dims
    # Compare fp16 cuBLAS vs w8a16_wmma_g128 at M=64 and M=1 across exact model layers!
    L_gdn = mine.layers[0]
    L_attn = mine.layers[d.attn_layers[0]]
    shapes = [
        ("qzba", L_gdn["qzba"], L_gdn["qzba_wq"], L_gdn["qzba_ws"]),
        ("out", L_gdn["out"], L_gdn["out_wq"], L_gdn["out_ws"]),
        ("qkv", L_attn["qkv"], L_attn["qkv_wq"], L_attn["qkv_ws"]),
        ("o", L_attn["o"], L_attn["o_wq"], L_attn["o_ws"]),
        ("gate_up", L_gdn["gate_up"], L_gdn["gate_up_wq"], L_gdn["gate_up_ws"]),
        ("down", L_gdn["down"], L_gdn["down_wq"], L_gdn["down_ws"]),
        ("lm_head", mine.embed_h, mine.embed_wq, mine.embed_ws),
    ]
    for B in [1, 32, 64]:
        row = {}
        for name, w, wq, ws in shapes:
            x = torch.randn((B, w.shape[1]), device="cuda", dtype=torch.float16)
            t_fp16 = time_ms(lambda: F.linear(x, w), warmup=5, reps=40)
            t_w8 = time_ms(lambda: mine.ops.w8a16_linear_g128(x, wq, ws), warmup=5, reps=40)
            row[name] = {"fp16_ms": round(t_fp16, 4), "w8_ms": round(t_w8, 4), "sp": round(t_fp16 / t_w8, 3)}
        res[f"linear_B{B}"] = row

    # Profile torch.profiler top ops on decode_b64_ctx1024, decode_b1_ctx4096, prefill_b8_t4096
    for name, B, T, kind in [
        ("decode_b64_ctx1024", 64, 1024, "decode"),
        ("decode_b1_ctx4096", 1, 4096, "decode"),
        ("prefill_b8_t4096", 8, 4096, "prefill"),
        ("prefill_b1_t4096", 1, 4096, "prefill"),
    ]:
        p_ids = torch.randint(1000, 150000, (B, T), device="cuda")
        if kind == "decode":
            nxt = torch.randint(1000, 150000, (B,), device="cuda")
            mine.prefill(p_ids, T + 32)
            mine.decode(nxt)  # capture graph
            mine.prefill(p_ids, T + 32)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(4):
                    mine.decode(nxt)
            torch.cuda.synchronize()
        else:
            mine.prefill(p_ids, T)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                mine.prefill(p_ids, T)
            torch.cuda.synchronize()
        evs = sorted(prof.key_averages(), key=lambda e: e.device_time_total, reverse=True)[:12]
        tot = sum(e.device_time_total for e in prof.key_averages())
        res[f"prof_{name}"] = {
            "total_gpu_ms": round(tot / 1e3 / (4 if kind == "decode" else 1), 3),
            "top": [
                {"name": e.key[:55], "ms": round(e.device_time_total / 1e3 / (4 if kind == "decode" else 1), 4),
                 "pct": round(100.0 * e.device_time_total / max(tot, 1), 1), "calls": e.count}
                for e in evs
            ],
        }
        mine._evict_graphs_until(10**12)
        torch.cuda.empty_cache()
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", nargs="?", default="my_submission")
    ap.add_argument("--out", default="/tmp/score.json")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.submission))
    import solution as sub_mod

    sub = load_submission(a.submission)
    path = model_path()
    dims = load_dims(path)
    weights = load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())
    P = LayerParams(base.model)

    out = {"gpu": torch.cuda.get_device_name(0), "sm": torch.cuda.get_device_capability(0)}
    out["gdn_prefill"] = [
        profile_gdn_prefill(sub_mod, P, 64, 512),
        profile_gdn_prefill(sub_mod, P, 1, 16384),
        profile_gdn_prefill(sub_mod, P, 8, 4096),
    ]
    out["bandwidth"] = profile_bandwidth(sub, P)
    del base
    torch.cuda.empty_cache()

    mine = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
    out["backbone"] = profile_backbone_ops(mine)

    print(json.dumps(out, indent=2))
    json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
