"""Optimized Backbone for Qwen3.5-0.8B (Phase 5):
- Concatenated linear projections (qzba, qkv, gate+up) -> fewer matmuls & higher occupancy
- Pure fp16 residual stream with fused add+rmsnorm_zc, swiglu_fp16, and split_qzba_prefill
- Zero-copy strided GDN decode chain + Split-K GQA Flash-Decode (scans 0..pos only, no mask)
- Bounded LRU CUDA Graph decode cache + batch-chunked prefill for large B*T
"""
from collections import OrderedDict
import torch
import torch.nn.functional as F

from gdnbench.model import rmsnorm_zc, rotate_half


def _quantize_g128(w_half: torch.Tensor):
    N, K = w_half.shape
    wf = w_half.float().view(N, K // 128, 128)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    wq = torch.round(wf / scale).clamp(-127, 127).to(torch.int8).view(N, K).contiguous()
    ws = scale.half().squeeze(-1).contiguous()
    return wq, ws


class FastBackbone:
    def __init__(self, weights: dict, dims, rmsnorm_fn=None, ops=None):
        self.dims = d = dims
        self.rmsnorm = rmsnorm_fn or rmsnorm_zc
        self.ops = ops
        self.lin_layers = [i for i, t in enumerate(d.layer_types) if t == "linear_attention"]
        w_embed = weights["embed_tokens.weight"]
        self.embed_h = w_embed.half().contiguous()
        self.embed_wq, self.embed_ws = _quantize_g128(self.embed_h)
        self.device = w_embed.device
        self.dtype = w_embed.dtype
        self.final_norm = weights["norm.weight"]

        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            gate_up = torch.cat(
                [weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]],
                dim=0,
            ).half().contiguous()
            down = weights[p + "mlp.down_proj.weight"].half().contiguous()
            gate_up_wq, gate_up_ws = _quantize_g128(gate_up)
            down_wq, down_ws = _quantize_g128(down)
            L = {
                "type": t,
                "in_norm": weights[p + "input_layernorm.weight"],
                "post_norm": weights[p + "post_attention_layernorm.weight"],
                "gate_up": gate_up,
                "gate_up_wq": gate_up_wq,
                "gate_up_ws": gate_up_ws,
                "down": down,
                "down_wq": down_wq,
                "down_ws": down_ws,
                "inter": gate_up.shape[0] // 2,
            }
            if t == "linear_attention":
                q = p + "linear_attn."
                qzba = torch.cat(
                    [
                        weights[q + "in_proj_qkv.weight"],
                        weights[q + "in_proj_z.weight"],
                        weights[q + "in_proj_b.weight"],
                        weights[q + "in_proj_a.weight"],
                    ],
                    dim=0,
                ).half().contiguous()
                out_w = weights[q + "out_proj.weight"].half().contiguous()
                qzba_wq, qzba_ws = _quantize_g128(qzba)
                out_wq, out_ws = _quantize_g128(out_w)
                L.update(
                    qzba=qzba,
                    qzba_wq=qzba_wq,
                    qzba_ws=qzba_ws,
                    out=out_w,
                    out_wq=out_wq,
                    out_ws=out_ws,
                    conv_w=weights[q + "conv1d.weight"].squeeze(1).contiguous(),
                    A_log=weights[q + "A_log"].float().contiguous(),
                    dt_bias=weights[q + "dt_bias"].float().contiguous(),
                    norm_w=weights[q + "norm.weight"].float().contiguous(),
                )
            else:
                q = p + "self_attn."
                qkv = torch.cat(
                    [
                        weights[q + "q_proj.weight"],
                        weights[q + "k_proj.weight"],
                        weights[q + "v_proj.weight"],
                    ],
                    dim=0,
                ).half().contiguous()
                o_w = weights[q + "o_proj.weight"].half().contiguous()
                qkv_wq, qkv_ws = _quantize_g128(qkv)
                o_wq, o_ws = _quantize_g128(o_w)
                L.update(
                    qkv=qkv,
                    qkv_wq=qkv_wq,
                    qkv_ws=qkv_ws,
                    q_out_dim=weights[q + "q_proj.weight"].shape[0],
                    kv_out_dim=weights[q + "k_proj.weight"].shape[0],
                    o=o_w,
                    o_wq=o_wq,
                    o_ws=o_ws,
                    q_norm=weights[q + "q_norm.weight"],
                    k_norm=weights[q + "k_norm.weight"],
                )
            self.layers.append(L)

        # Precompute RoPE cos/sin table up to 8192 positions
        max_pos = 8192
        inv_freq = 1.0 / (
            d.rope_theta
            ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim)
        )
        pos = torch.arange(max_pos, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_table_h = emb.cos().half().contiguous()
        self.sin_table_h = emb.sin().half().contiguous()

        self.slots = None
        self.conv_cache = {}
        self.ssm_cache = {}
        self.k_cache = {}
        self.v_cache = {}
        self.pos = 0
        self.B = 0
        self.max_len = 0
        self._need_cache_sync = False

        self._graphs = OrderedDict()
        self._graph_bytes = 0

    def set_slots(self, slots):
        self.slots = slots

    def _estimate_cache_bytes(self, B: int, max_len: int) -> int:
        d = self.dims
        n_lin = len(self.lin_layers)
        n_attn = len(d.attn_layers)
        conv_b = n_lin * B * d.conv_dim * 4 * 2
        ssm_b = n_lin * B * d.lin_heads * d.lin_dv * d.lin_dv * 4
        kv_b = n_attn * 2 * B * d.n_kv_heads * max_len * d.head_dim * 2
        return conv_b + ssm_b + kv_b

    def _evict_graphs_until(self, reserve_bytes: int):
        evicted = False
        while self._graphs and (len(self._graphs) >= 2 or self._graph_bytes + reserve_bytes > 1_500_000_000):
            _, old = self._graphs.popitem(last=False)
            self._graph_bytes -= old["bytes"]
            del old
            evicted = True
        if evicted:
            torch.cuda.empty_cache()

    def _gdn_prefill(self, i, L, x):
        d = self.dims
        B, T, _ = x.shape
        qzba = F.linear(x, L["qzba"])
        C = d.conv_dim
        Z_dim = d.lin_heads * d.lin_dv
        H = d.lin_heads
        qkv, conv_s = self.ops.conv1d_prefill_qzba_fp16(qzba, L["conv_w"], B, T, C, Z_dim, H)
        y, ssm_s = self.ops.gdn_prefill_qzba_fp16(
            qkv, qzba, L["A_log"], L["dt_bias"], L["norm_w"], B, T, C, Z_dim, H, d.eps
        )
        out = F.linear(y, L["out"])
        return out, conv_s, ssm_s

    def _attn_prefill(self, i, L, x, cos, sin, T, b0=0, b1=None):
        d = self.dims
        B = x.shape[0]
        if b1 is None:
            b1 = B
        qkv = F.linear(x, L["qkv"])
        q_raw, k_raw, v_raw = qkv.split([L["q_out_dim"], L["kv_out_dim"], L["kv_out_dim"]], dim=-1)
        qg = q_raw.view(B, T, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = self.ops.rmsnorm_zc_fp16(q, L["q_norm"], d.eps).transpose(1, 2)
        k = self.ops.rmsnorm_zc_fp16(k_raw.view(B, T, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
        v = v_raw.view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        self.k_cache[i][b0:b1, :, :T] = k
        self.v_cache[i][b0:b1, :, :T] = v
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=d.head_dim ** -0.5
        )
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return F.linear(out, L["o"])

    def _mlp_prefill(self, L, x):
        B, T, hidden = x.shape
        BT = B * T
        inter = L["inter"]
        if BT <= 16384:
            gu = F.linear(x, L["gate_up"])
            return F.linear(self.ops.swiglu_fp16(gu, inter), L["down"])
        x_flat = x.reshape(BT, hidden)
        out_flat = torch.empty((BT, hidden), device=x.device, dtype=torch.float16)
        for s in range(0, BT, 16384):
            e = min(s + 16384, BT)
            gu = F.linear(x_flat[s:e], L["gate_up"])
            out_flat[s:e] = F.linear(self.ops.swiglu_fp16(gu, inter), L["down"])
        return out_flat.view(B, T, hidden)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        d = self.dims
        B, T = input_ids.shape
        self.B = B
        self.max_len = max_len
        self.pos = T
        key = (B, max_len)
        entry = self._graphs.get(key)

        self.conv_cache = {}
        self.ssm_cache = {}
        self.k_cache = {}
        self.v_cache = {}

        if entry is not None:
            self._graphs.move_to_end(key)
            self.conv_cache = dict(entry["conv"])
            self.ssm_cache = dict(entry["ssm"])
            self.k_cache = dict(entry["k"])
            self.v_cache = dict(entry["v"])
            self._need_cache_sync = False
        else:
            est_bytes = self._estimate_cache_bytes(B, max_len)
            self._evict_graphs_until(est_bytes)
            if max_len > self.cos_table_h.shape[0]:
                inv_freq = 1.0 / (
                    d.rope_theta
                    ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim)
                )
                pos = torch.arange(max_len, device=self.device, dtype=torch.float)
                emb = torch.cat((pos[:, None] * inv_freq[None], pos[:, None] * inv_freq[None]), dim=-1)
                self.cos_table_h = emb.cos().half().contiguous()
                self.sin_table_h = emb.sin().half().contiguous()
            for i in d.attn_layers:
                self.k_cache[i] = torch.empty(B, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=torch.float16)
                self.v_cache[i] = torch.empty_like(self.k_cache[i])
            self._need_cache_sync = True

        cos = self.cos_table_h[:T]
        sin = self.sin_table_h[:T]
        n_layers = len(self.layers)

        if B * T > 32768 and B > 1:
            b_step = max(1, 32768 // T)
            for i in self.lin_layers:
                if i not in self.conv_cache:
                    self.conv_cache[i] = torch.empty((B, d.conv_dim, 4), device=self.device, dtype=self.dtype)
                    self.ssm_cache[i] = torch.empty((B, d.lin_heads, d.lin_dv, d.lin_dv), device=self.device, dtype=torch.float32)
            logits_out = torch.empty((B, self.embed_h.shape[0]), device=self.device, dtype=torch.float16)
            for b0 in range(0, B, b_step):
                b1 = min(b0 + b_step, B)
                h = F.embedding(input_ids[b0:b1], self.embed_h)
                x = self.ops.rmsnorm_zc_fp16(h, self.layers[0]["in_norm"], d.eps)
                for i, L in enumerate(self.layers):
                    if L["type"] == "linear_attention":
                        dx, conv_s, ssm_s = self._gdn_prefill(i, L, x)
                        self.conv_cache[i][b0:b1].copy_(conv_s)
                        self.ssm_cache[i][b0:b1].copy_(ssm_s)
                        del conv_s, ssm_s
                    else:
                        dx = self._attn_prefill(i, L, x, cos, sin, T, b0=b0, b1=b1)
                    x = self.ops.add_rmsnorm_zc_fp16(h, dx, L["post_norm"], d.eps)
                    mlp_out = self._mlp_prefill(L, x)
                    if i + 1 < n_layers:
                        x = self.ops.add_rmsnorm_zc_fp16(h, mlp_out, self.layers[i + 1]["in_norm"], d.eps)
                    else:
                        h[:, -1:].add_(mlp_out[:, -1:])
                x_last = self.ops.rmsnorm_zc_fp16(h[:, -1:], self.final_norm, d.eps)
                logits_out[b0:b1] = F.linear(x_last, self.embed_h)[:, 0]
            return logits_out

        h = F.embedding(input_ids, self.embed_h)
        x = self.ops.rmsnorm_zc_fp16(h, self.layers[0]["in_norm"], d.eps)
        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                dx, conv_s, ssm_s = self._gdn_prefill(i, L, x)
                if entry is not None:
                    self.conv_cache[i].copy_(conv_s)
                    self.ssm_cache[i].copy_(ssm_s)
                    del conv_s, ssm_s
                else:
                    self.conv_cache[i] = conv_s
                    self.ssm_cache[i] = ssm_s
            else:
                dx = self._attn_prefill(i, L, x, cos, sin, T)
            x = self.ops.add_rmsnorm_zc_fp16(h, dx, L["post_norm"], d.eps)
            mlp_out = self._mlp_prefill(L, x)
            if i + 1 < n_layers:
                x = self.ops.add_rmsnorm_zc_fp16(h, mlp_out, self.layers[i + 1]["in_norm"], d.eps)
            else:
                h[:, -1:].add_(mlp_out[:, -1:])

        x_last = self.ops.rmsnorm_zc_fp16(h[:, -1:], self.final_norm, d.eps)
        return F.linear(x_last, self.embed_h)[:, 0]

    def _decode_step_impl(self, input_ids, pos_tensor, conv_cache, ssm_cache, k_cache, v_cache, ws):
        d = self.dims
        B = input_ids.shape[0]
        use_w8 = B <= 4
        # At 4 < B <= 32, W8A16 WMMA beats cuBLAS fp16 on wide N >= 7000 (qzba, gate_up, lm_head)
        use_w8_wide = B <= 32
        h = F.embedding(input_ids[:, None], self.embed_h)
        x = self.ops.rmsnorm_zc_fp16(h, self.layers[0]["in_norm"], d.eps)
        C = d.conv_dim
        Z_dim = d.lin_heads * d.lin_dv
        H = d.lin_heads
        D = d.lin_dv
        qzba_stride = C + Z_dim + 2 * H
        n_layers = len(self.layers)
        n_splits = ws["n_splits"]
        scale = d.head_dim ** -0.5

        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                qzba = (
                    self.ops.w8a16_linear_g128(x[:, 0], L["qzba_wq"], L["qzba_ws"])
                    if use_w8_wide
                    else F.linear(x[:, 0], L["qzba"])
                )
                self.ops.gdn_decode_step_fp16(
                    qzba, conv_cache[i], L["conv_w"], ws["q1"],
                    L["A_log"], L["dt_bias"], ssm_cache[i], ws["o"], L["norm_w"], ws["y"],
                    B, C, H, D, qzba_stride, C, C + Z_dim, C + Z_dim + H, d.eps,
                )
                dx = (
                    self.ops.w8a16_linear_g128(ws["y"], L["out_wq"], L["out_ws"]).view(B, 1, -1)
                    if use_w8
                    else F.linear(ws["y"].view(B, 1, -1), L["out"])
                )
            else:
                qkv = (
                    self.ops.w8a16_linear_g128(x[:, 0], L["qkv_wq"], L["qkv_ws"])
                    if use_w8
                    else F.linear(x[:, 0], L["qkv"])
                )
                self.ops.gqa_flash_decode(
                    qkv, L["q_norm"], L["k_norm"], self.cos_table_h, self.sin_table_h, pos_tensor,
                    ws["q_attn"], k_cache[i], v_cache[i],
                    ws["partial_m"], ws["partial_l"], ws["partial_o"], ws["attn_out"],
                    B, self.max_len, n_splits, d.eps, scale,
                )
                dx = (
                    self.ops.w8a16_linear_g128(ws["attn_out"], L["o_wq"], L["o_ws"]).view(B, 1, -1)
                    if use_w8
                    else F.linear(ws["attn_out"].view(B, 1, -1), L["o"])
                )
            x = self.ops.add_rmsnorm_zc_fp16(h, dx, L["post_norm"], d.eps)
            gu = (
                self.ops.w8a16_linear_g128(x[:, 0], L["gate_up_wq"], L["gate_up_ws"]).view(B, 1, -1)
                if use_w8_wide
                else F.linear(x, L["gate_up"])
            )
            act = self.ops.swiglu_fp16(gu, L["inter"])
            mlp_out = (
                self.ops.w8a16_linear_g128(act[:, 0], L["down_wq"], L["down_ws"]).view(B, 1, -1)
                if use_w8
                else F.linear(act, L["down"])
            )
            next_w = self.layers[i + 1]["in_norm"] if i + 1 < n_layers else self.final_norm
            x = self.ops.add_rmsnorm_zc_fp16(h, mlp_out, next_w, d.eps)

        return (
            self.ops.w8a16_linear_g128(x[:, 0], self.embed_wq, self.embed_ws)
            if use_w8
            else F.linear(x[:, 0], self.embed_h)
        )

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.shape[0]
        key = (B, self.max_len)
        entry = self._graphs.get(key)
        if entry is None:
            d = self.dims
            est_bytes = self._estimate_cache_bytes(B, self.max_len)
            self._evict_graphs_until(est_bytes)

            saved_conv = {i: v.cpu() for i, v in self.conv_cache.items()}
            saved_ssm = {i: v.cpu() for i, v in self.ssm_cache.items()}

            static_ids = input_ids.clone()
            static_pos = torch.tensor([self.pos], device=self.device, dtype=torch.long)
            static_conv = dict(self.conv_cache)
            static_ssm = dict(self.ssm_cache)
            static_k = dict(self.k_cache)
            static_v = dict(self.v_cache)

            n_splits = 32 if B <= 4 else 8
            ws = {
                "n_splits": n_splits,
                "q1": torch.empty((B, d.conv_dim), device=self.device, dtype=torch.bfloat16),
                "o": torch.empty((B, d.lin_heads, d.lin_dv), device=self.device, dtype=torch.bfloat16),
                "y": torch.empty((B, d.lin_heads * d.lin_dv), device=self.device, dtype=torch.float16),
                "q_attn": torch.empty((B, d.n_heads, d.head_dim), device=self.device, dtype=torch.float16),
                "attn_out": torch.empty((B, d.n_heads * d.head_dim), device=self.device, dtype=torch.float16),
                "partial_m": torch.empty((B, d.n_kv_heads, n_splits, 4), device=self.device, dtype=torch.float32),
                "partial_l": torch.empty((B, d.n_kv_heads, n_splits, 4), device=self.device, dtype=torch.float32),
                "partial_o": torch.empty((B, d.n_kv_heads, n_splits, 4, d.head_dim), device=self.device, dtype=torch.float32),
            }

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._decode_step_impl(
                        static_ids, static_pos, static_conv, static_ssm, static_k, static_v, ws
                    )
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_logits = self._decode_step_impl(
                    static_ids, static_pos, static_conv, static_ssm, static_k, static_v, ws
                )
            entry = {
                "graph": g,
                "bytes": est_bytes,
                "ids": static_ids,
                "pos": static_pos,
                "ws": ws,
                "conv": static_conv,
                "ssm": static_ssm,
                "k": static_k,
                "v": static_v,
                "logits": static_logits,
            }
            self._graphs[key] = entry
            self._graph_bytes += est_bytes

            for i in static_conv:
                static_conv[i].copy_(saved_conv[i])
                static_ssm[i].copy_(saved_ssm[i])
            del saved_conv, saved_ssm
        else:
            self._graphs.move_to_end(key)

        self._need_cache_sync = False
        entry["ids"].copy_(input_ids)
        entry["pos"].fill_(self.pos)
        entry["graph"].replay()
        self.pos += 1
        return entry["logits"].clone()
