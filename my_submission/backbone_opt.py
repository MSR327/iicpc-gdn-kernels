"""Optimized Backbone for Qwen3.5-0.8B (Phase 5):
- Concatenated linear projections (qzba, qkv, gate+up) -> fewer matmuls & higher occupancy
- Precomputed RoPE cos/sin table (no per-step arange/trig)
- CUDA Graph capture for decode steps (keyed by (B, max_len)) with static KV cache & index_copy_
"""
import torch
import torch.nn.functional as F

from gdnbench.model import rmsnorm_zc, rotate_half


class FastBackbone:
    def __init__(self, weights: dict, dims, rmsnorm_fn=None):
        self.dims = d = dims
        self.rmsnorm = rmsnorm_fn or rmsnorm_zc
        self.embed = weights["embed_tokens.weight"]
        self.embed_h = self.embed.half().contiguous()
        self.device = self.embed.device
        self.dtype = self.embed.dtype
        self.final_norm = weights["norm.weight"]

        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            gate_up = torch.cat(
                [weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]],
                dim=0,
            ).half().contiguous()
            L = {
                "type": t,
                "in_norm": weights[p + "input_layernorm.weight"],
                "post_norm": weights[p + "post_attention_layernorm.weight"],
                "gate_up": gate_up,
                "down": weights[p + "mlp.down_proj.weight"].half().contiguous(),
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
                L.update(
                    qzba=qzba,
                    out=weights[q + "out_proj.weight"].half().contiguous(),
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
                L.update(
                    qkv=qkv,
                    q_out_dim=weights[q + "q_proj.weight"].shape[0],
                    kv_out_dim=weights[q + "k_proj.weight"].shape[0],
                    o=weights[q + "o_proj.weight"].half().contiguous(),
                    q_norm=weights[q + "q_norm.weight"],
                    k_norm=weights[q + "k_norm.weight"],
                )
            self.layers.append(L)

        # Precompute RoPE cos/sin table up to max supported length (4096 + 256 + margin)
        max_pos = 4608
        inv_freq = 1.0 / (
            d.rope_theta
            ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim)
        )
        pos = torch.arange(max_pos, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_table = emb.cos().to(self.dtype).contiguous()
        self.sin_table = emb.sin().to(self.dtype).contiguous()

        self.slots = None
        self.conv_cache = {}
        self.ssm_cache = {}
        self.k_cache = {}
        self.v_cache = {}
        self.pos = 0
        self.B = 0
        self.max_len = 0

        # CUDA graph cache keyed by (B, max_len)
        self._graphs = {}

    def set_slots(self, slots):
        self.slots = slots

    def _gdn_prefill(self, i, L, x):
        d = self.dims
        B, T, _ = x.shape
        qzba = F.linear(x.half(), L["qzba"]).bfloat16()
        C = d.conv_dim
        Z_dim = d.lin_heads * d.lin_dv
        H = d.lin_heads
        qkv, z, b, a = qzba.split([C, Z_dim, H, H], dim=-1)
        qkv, self.conv_cache[i] = self.slots.conv1d_prefill(qkv.contiguous(), L["conv_w"])
        o, self.ssm_cache[i] = self.slots.gdn_prefill(
            qkv.contiguous(), a.contiguous(), b.contiguous(), L["A_log"], L["dt_bias"]
        )
        y = self.slots.gated_rmsnorm(
            o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv).contiguous(), L["norm_w"], d.eps
        )
        return F.linear(y.reshape(B, T, -1).half(), L["out"]).bfloat16()

    def _attn_prefill(self, i, L, x, cos, sin, T):
        d = self.dims
        B = x.shape[0]
        qkv = F.linear(x.half(), L["qkv"]).bfloat16()
        q_raw, k_raw, v_raw = qkv.split([L["q_out_dim"], L["kv_out_dim"], L["kv_out_dim"]], dim=-1)
        qg = q_raw.view(B, T, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = self.rmsnorm(q, L["q_norm"], d.eps).transpose(1, 2)
        k = self.rmsnorm(k_raw.view(B, T, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
        v = v_raw.view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        self.k_cache[i][:, :, :T] = k
        self.v_cache[i][:, :, :T] = v
        out = F.scaled_dot_product_attention(
            q.half(), k.half(), v.half(), is_causal=True, enable_gqa=True, scale=d.head_dim ** -0.5
        ).bfloat16()
        out = out.transpose(1, 2).reshape(B, T, -1)
        out = out * torch.sigmoid(gate)
        return F.linear(out.half(), L["o"]).bfloat16()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        d = self.dims
        B, T = input_ids.shape
        self.B = B
        self.max_len = max_len
        self.pos = T
        self._need_cache_sync = True
        self.conv_cache.clear()
        self.ssm_cache.clear()
        self.k_cache.clear()
        self.v_cache.clear()
        for i in d.attn_layers:
            self.k_cache[i] = torch.zeros(B, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=self.dtype)
            self.v_cache[i] = torch.zeros_like(self.k_cache[i])

        h = F.embedding(input_ids, self.embed)
        cos = self.cos_table[:T]
        sin = self.sin_table[:T]
        for i, L in enumerate(self.layers):
            r = h
            x = self.rmsnorm(h, L["in_norm"], d.eps)
            x = self._gdn_prefill(i, L, x) if L["type"] == "linear_attention" else self._attn_prefill(i, L, x, cos, sin, T)
            h = r + x
            r = h
            x = self.rmsnorm(h, L["post_norm"], d.eps)
            gu = F.linear(x.half(), L["gate_up"])
            g_part, u_part = gu.chunk(2, dim=-1)
            h = r + F.linear(F.silu(g_part) * u_part, L["down"]).bfloat16()

        h = self.rmsnorm(h[:, -1:], self.final_norm, d.eps)
        return F.linear(h.half(), self.embed_h)[:, 0]

    def _decode_step_impl(self, input_ids, pos_tensor, attn_mask, conv_cache, ssm_cache, k_cache, v_cache):
        d = self.dims
        B = input_ids.shape[0]
        h = F.embedding(input_ids[:, None], self.embed)
        cos = self.cos_table.index_select(0, pos_tensor)[None, None]
        sin = self.sin_table.index_select(0, pos_tensor)[None, None]
        rd = d.rotary_dim
        C = d.conv_dim
        Z_dim = d.lin_heads * d.lin_dv
        H = d.lin_heads

        for i, L in enumerate(self.layers):
            r = h
            x = self.rmsnorm(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                qzba = F.linear(x[:, 0].half(), L["qzba"]).bfloat16()
                qkv, z, b, a = qzba.split([C, Z_dim, H, H], dim=-1)
                q1 = self.slots.conv1d_decode(qkv.contiguous(), conv_cache[i], L["conv_w"])
                o = self.slots.gdn_decode(
                    q1.contiguous(), a.contiguous(), b.contiguous(), L["A_log"], L["dt_bias"], ssm_cache[i]
                )
                y = self.slots.gated_rmsnorm(
                    o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv).contiguous(), L["norm_w"], d.eps
                )
                x = F.linear(y.reshape(B, 1, -1).half(), L["out"]).bfloat16()
            else:
                qkv = F.linear(x.half(), L["qkv"]).bfloat16()
                q_raw, k_raw, v_raw = qkv.split([L["q_out_dim"], L["kv_out_dim"], L["kv_out_dim"]], dim=-1)
                qg = q_raw.view(B, 1, d.n_heads, 2 * d.head_dim)
                q, gate = qg.chunk(2, dim=-1)
                gate = gate.reshape(B, 1, -1)
                q = self.rmsnorm(q, L["q_norm"], d.eps).transpose(1, 2)
                k = self.rmsnorm(k_raw.view(B, 1, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
                v = v_raw.view(B, 1, d.n_kv_heads, d.head_dim).transpose(1, 2)
                q = torch.cat((q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]), dim=-1)
                k = torch.cat((k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]), dim=-1)
                k_cache[i].index_copy_(2, pos_tensor, k)
                v_cache[i].index_copy_(2, pos_tensor, v)
                out = F.scaled_dot_product_attention(
                    q.half(), k_cache[i].half(), v_cache[i].half(), attn_mask=attn_mask, enable_gqa=True, scale=d.head_dim ** -0.5
                ).bfloat16()
                out = out.transpose(1, 2).reshape(B, 1, -1) * torch.sigmoid(gate)
                x = F.linear(out.half(), L["o"]).bfloat16()
            h = r + x
            r = h
            x = self.rmsnorm(h, L["post_norm"], d.eps)
            gu = F.linear(x.half(), L["gate_up"])
            g_part, u_part = gu.chunk(2, dim=-1)
            h = r + F.linear(F.silu(g_part) * u_part, L["down"]).bfloat16()

        h = self.rmsnorm(h, self.final_norm, d.eps)
        return F.linear(h.half(), self.embed_h)[:, 0]

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.shape[0]
        key = (B, self.max_len)
        entry = self._graphs.get(key)
        if entry is None:
            static_ids = input_ids.clone()
            static_pos = torch.tensor([self.pos], device=self.device, dtype=torch.long)
            arange_len = torch.arange(self.max_len, device=self.device, dtype=torch.long)
            static_mask = (arange_len <= static_pos).view(1, 1, 1, self.max_len)
            static_conv = {i: v.clone() for i, v in self.conv_cache.items()}
            static_ssm = {i: v.clone() for i, v in self.ssm_cache.items()}
            static_k = {i: v.clone() for i, v in self.k_cache.items()}
            static_v = {i: v.clone() for i, v in self.v_cache.items()}

            # Warmup before capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._decode_step_impl(
                        static_ids, static_pos, static_mask, static_conv, static_ssm, static_k, static_v
                    )
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_logits = self._decode_step_impl(
                    static_ids, static_pos, static_mask, static_conv, static_ssm, static_k, static_v
                )
            entry = {
                "graph": g,
                "ids": static_ids,
                "pos": static_pos,
                "arange": arange_len,
                "mask": static_mask,
                "conv": static_conv,
                "ssm": static_ssm,
                "k": static_k,
                "v": static_v,
                "logits": static_logits,
            }
            self._graphs[key] = entry
            # Copy current prefill state into static caches on first decode step
            for i in static_conv:
                static_conv[i].copy_(self.conv_cache[i])
                static_ssm[i].copy_(self.ssm_cache[i])
            for i in static_k:
                static_k[i].copy_(self.k_cache[i])
                static_v[i].copy_(self.v_cache[i])
        else:
            # On first decode step after a new prefill, sync prefill caches into static caches
            if self.pos == entry.get("last_prefill_sync_pos", -1):
                pass
            if getattr(self, "_need_cache_sync", True):
                for i in entry["conv"]:
                    entry["conv"][i].copy_(self.conv_cache[i])
                    entry["ssm"][i].copy_(self.ssm_cache[i])
                for i in entry["k"]:
                    entry["k"][i].copy_(self.k_cache[i])
                    entry["v"][i].copy_(self.v_cache[i])

        self._need_cache_sync = False
        entry["ids"].copy_(input_ids)
        entry["pos"].fill_(self.pos)
        entry["mask"].copy_((entry["arange"] <= entry["pos"]).view(1, 1, 1, self.max_len))
        entry["graph"].replay()
        self.pos += 1
        return entry["logits"].clone()
