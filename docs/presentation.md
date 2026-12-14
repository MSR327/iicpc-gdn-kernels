# Track B Presentation & Ablation Summary (`Qwen/Qwen3.5-0.8B` on Tesla T4 `sm_75`)

## 1. Key Insight: Why Five Slot Kernels Alone Hit a 1.24x Wall
Running `profile_slots.py` on the baseline `SlotBackbone` revealed that even infinitely fast (0 ms) implementations of the 5 slots yield an end-to-end ceiling of only **1.11x** (`prefill_b1_t4096`), **1.10x** (`prefill_b8_t512`), **1.24x** (`decode_b1_ctx512`), and **1.13x** (`decode_b32_ctx256`). Breaking through required co-designing custom CUDA/WMMA slot kernels **and** rebuilding the `Backbone` execution engine around Turing `sm_75` hardware constraints.

## 2. Final Verified Scoreboard (`evaluate.py`, non-`--quick`, Colab Tesla T4)

### Part 1 — Kernel Slots (40 pts, Geomean = **8.30x**)
| Kernel | Status | Speedup | Key Benchmark Timings | Accuracy |
|---|---|---:|---|---|
| `conv1d_prefill` | PASS (10/10) | **22.65x** | `1x4096`: 0.512 ms · `4x2048`: 1.053 ms · `1x16384`: 2.103 ms | `rel_l2 = 0.0` |
| `conv1d_decode` | PASS (11/11) | **6.52x** | `B=1`: 0.0048 ms · `B=32`: 0.0205 ms · `B=256`: 0.1332 ms | `rel_l2 = 0.0` |
| `gdn_prefill` | PASS (10/10) | **5.82x** | `1x4096`: 3.667 ms · `4x2048`: 7.449 ms · `1x16384`: 14.059 ms | `rel_l2 <= 1.47e-3` |
| `gdn_decode` | PASS (11/11) | **5.20x** | `B=1`: 0.0129 ms · `B=32`: 0.3239 ms · `B=256`: 2.546 ms | `rel_l2 <= 1.3e-4` |
| `gated_rmsnorm` | PASS (16/16) | **8.83x** | `16`: 0.0044 ms · `4096`: 0.0176 ms · `262144`: 0.7825 ms | `rel_l2 <= 9.6e-6` |

### Part 2 — End-to-End `FastBackbone` (40 pts, Geomean = **7.69x**)
- **Correctness:** Tie-aware top-1 agreement **0.9971** over 1,712 positions (5 mismatches; strict 0.9737), KL mean **6.64e-04** (gates: `>= 0.98`, `<= 1e-2`) -> **PASS**.
- `prefill_b1_t4096`: `2713.09 ms -> 376.07 ms` (**7.22x**)
- `prefill_b8_t512`: `2287.94 ms -> 308.72 ms` (**7.42x**)
- `decode_b1_ctx512`: `42.49 ms -> 4.03 ms` (**10.51x**)
- `decode_b32_ctx256`: `97.21 ms -> 15.62 ms` (**6.22x**)

## 3. E2E Optimization Trajectory (Ablation Progression on T4)
1. **Baseline `SlotBackbone` + v2/v3 kernels (`bf16` linears):** `1.73x` E2E geomean (`top1 = 0.9907`).
2. **Concatenated projections (`qzba, qkv, gate_up`) + CUDA Graphs + FP16 Tensor Cores (`sm_75` has no native BF16 tensor cores):** jumped to `4.28x` E2E (`prefill` 3.88x, `decode_b1` 5.22x, `top1 = 0.9982`).
3. **OOM hardening + FP16 KV cache (`max_len` cache reuse, LRU graph eviction, batch/MLP chunking):** `4.26x` E2E, `top1 = 0.9988`, `(64, 4096, 4352)` stress pass (`12.06 GB` peak).
4. **Pure-CUDA + WMMA `gdn_prefill` (`tri_inv_64` + `chunk_fwd_h_wmma` + `fused_prep_decay_64` + cuBLAS `baddbmm_`):** `gdn_prefill` `1.10x -> 5.82x`; E2E jumped to `5.55x` (`prefill` `6.42x`, `top1 = 1.0000`, 0 mismatches).
5. **FP16 residual stream + fused `add_rmsnorm_zc_fp16` / `swiglu_fp16` + zero-copy GDN decode + Split-K GQA Flash-Decoding (`0..pos` scan, no mask):** E2E jumped to `6.80x` (`decode_b1` `6.14x`, `decode_b32` `6.14x`, `top1 = 1.0000`, 0 mismatches).
6. **Group-128 `W8A16` quantized GEMV (`B <= 4`, cutting LM head `3.13 ms -> 1.08 ms`):** E2E reached **7.69x** (`decode_b1` `4.03 ms` / **10.51x**, `top1 = 0.9971`).

## 4. Documented Negative Results
- **Pure-Triton `[64, 128]` `gdn_prefill` with loop-based `_solve_tril`:** `0.21x–0.37x` due to register spilling on Turing (`65K` regs/SM) and slow scalar `tl.load` loops; fixed via CUDA SMEM block inversion `tri_inv_64` + WMMA `chunk_fwd_h_wmma`.
- **Single `[64, 128]` `tl.dot` in Triton `_fwd_h_v2`:** `19.9–30.9 ms` (`4x` slower than split `64+64` tiles) due to SMEM/register spills on `sm_75`.
- **`float4` (`vc=8, kr=8`) `gdn_decode`:** regressed from `5.23x` to `5.03x` (`B=256: 2.55 -> 2.65 ms`) because dividing a 32-thread warp across 4 `k`-stripes broke 128-byte coalesced row transactions. Reverted to full-warp coalescing.
- **`W8A8` (`torch._int_mm`) at `B=32`:** `0.18x–0.93x` (slower than `fp16` cuBLAS across all layer shapes due to activation quant overhead and un-tuned small-`M` `imma`). Kept `B > 4` on `fp16` cuBLAS.
- **Per-row `int8` `W8A16` on LM head:** dropped `top1` to `0.9877` (`21/1712` mismatches). Switching to `group_size=128` restored `0.9936` (and `0.9971` when combined with `fp16` prefill).
