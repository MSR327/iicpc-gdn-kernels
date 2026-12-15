# Track B Presentation & Ablation Summary (`Qwen/Qwen3.5-0.8B` on Tesla T4 `sm_75`)

## 1. Key Insight: Why Five Slot Kernels Alone Hit a 1.24x Wall
Running `profile_slots.py` on the baseline `SlotBackbone` revealed that even infinitely fast (0 ms) implementations of the 5 slots yield an end-to-end ceiling of only **1.11x** (`prefill_b1_t4096`), **1.10x** (`prefill_b8_t512`), **1.24x** (`decode_b1_ctx512`), and **1.13x** (`decode_b32_ctx256`). Breaking through required co-designing custom CUDA/WMMA slot kernels **and** rebuilding the `Backbone` execution engine around Turing `sm_75` hardware constraints.

## 2. Final Verified Scoreboard (`evaluate.py`, non-`--quick`, Colab Tesla T4)

### Part 1 — Kernel Slots (40 pts, Geomean = **8.70x**)
| Kernel | Status | Speedup | Key Benchmark Timings | Accuracy |
|---|---|---:|---|---|
| `conv1d_prefill` | PASS (10/10) | **22.91x** | `1x4096`: 0.5079 ms · `4x2048`: 1.0397 ms · `1x16384`: 2.0822 ms | `rel_l2 = 0.0` |
| `conv1d_decode` | PASS (11/11) | **6.49x** | `B=1`: 0.0049 ms · `B=32`: 0.0205 ms · `B=256`: 0.1332 ms | `rel_l2 = 0.0` |
| `gdn_prefill` | PASS (10/10) | **7.38x** | `1x4096`: 3.1671 ms · `4x2048`: 6.6068 ms · `1x16384`: 12.3622 ms | `rel_l2 <= 1.89e-3` |
| `gdn_decode` | PASS (11/11) | **5.18x** | `B=1`: 0.0130 ms · `B=32`: 0.3243 ms · `B=256`: 2.5501 ms | `rel_l2 <= 1.27e-5` |
| `gated_rmsnorm` | PASS (16/16) | **8.76x** | `16`: 0.0047 ms · `4096`: 0.0178 ms · `262144`: 0.7844 ms | `rel_l2 <= 9.62e-6` |

### Part 2 — End-to-End `FastBackbone` (40 pts, Geomean = **8.69x**)
- **Correctness:** Tie-aware top-1 agreement **0.9942** over 1,712 positions (10 mismatches; strict 0.9708), KL mean **8.16e-04** (gates: `>= 0.98`, `<= 1e-2`) -> **PASS**.
- **256-Step Long-Context Audit (`eval_tokens.json`):** `long_top1 = 0.99696` (`7/2304` mismatches, strict `0.98394`), `kl_mean = 8.45e-04`; stress test `(64, 4096, max_len=4352)` peak = **11,352 MB** (`< 14.6 GB`).
- `prefill_b1_t4096`: `2676.79 ms -> 333.80 ms` (**7.99x**)
- `prefill_b8_t512`: `2281.73 ms -> 273.97 ms` (**8.36x**)
- `decode_b1_ctx512`: `49.74 ms -> 4.05 ms` (**12.26x**)
- `decode_b32_ctx256`: `97.01 ms -> 13.93 ms` (**6.96x**)

## 3. E2E Optimization Trajectory (Ablation Progression on T4)
1. **Baseline `SlotBackbone` + v2/v3 kernels (`bf16` linears):** `1.73x` E2E geomean (`top1 = 0.9907`).
2. **Concatenated projections (`qzba, qkv, gate_up`) + CUDA Graphs + FP16 Tensor Cores (`sm_75` has no native BF16 tensor cores):** jumped to `4.28x` E2E (`prefill` 3.88x, `decode_b1` 5.22x, `top1 = 0.9982`).
3. **OOM hardening + FP16 KV cache (`max_len` cache reuse, LRU graph eviction, batch/MLP chunking):** `4.26x` E2E, `top1 = 0.9988`, `(64, 4096, 4352)` stress pass (`12.06 GB` peak).
4. **Pure-CUDA + WMMA `gdn_prefill` (`tri_inv_64` + `chunk_fwd_h_wmma` + `fused_prep_decay_64` + cuBLAS `baddbmm_`):** `gdn_prefill` `1.10x -> 5.82x`; E2E jumped to `5.55x` (`prefill` `6.42x`, `top1 = 1.0000`, 0 mismatches).
5. **FP16 residual stream + fused `add_rmsnorm_zc_fp16` / `swiglu_fp16` + zero-copy GDN decode + Split-K GQA Flash-Decoding (`0..pos` scan, no mask):** E2E jumped to `6.80x` (`decode_b1` `6.14x`, `decode_b32` `6.14x`, `top1 = 1.0000`, 0 mismatches).
6. **Group-128 `W8A16` quantized GEMV (`B <= 4`, cutting LM head `3.13 ms -> 1.07 ms`):** E2E reached `7.69x` (`decode_b1` `4.03 ms`, `top1 = 0.9971`).
7. **WMMA `tri_inv_64` + `V_BLOCK=64` `chunk_fwd_h_wmma` (`grid=(2,BH)`):** `gdn_prefill` jumped `5.82x -> 7.38x` (`1x4096`: `3.67 -> 3.17 ms`, `1x16384`: `14.06 -> 12.36 ms`).
8. **Zero-copy `qzba` prefill fusion + selective `B<=32` wide-N `W8A16` WMMA (`__byte_perm` + `32x64`):** E2E jumped to **8.69x** (`prefill` `7.99x–8.36x`, `decode_b1` `12.26x`, `decode_b32` `6.96x`, `top1 = 0.9942`, `long_top1 = 0.99696`).

## 4. Documented Negative Results
- **Pure-Triton `[64, 128]` `gdn_prefill` with loop-based `_solve_tril`:** `0.21x–0.37x` due to register spilling on Turing (`65K` regs/SM) and slow scalar `tl.load` loops; fixed via CUDA SMEM block inversion `tri_inv_64` + WMMA `chunk_fwd_h_wmma`.
- **Single `[64, 128]` `tl.dot` in Triton `_fwd_h_v2`:** `19.9–30.9 ms` (`4x` slower than split `64+64` tiles) due to SMEM/register spills on `sm_75`.
- **`float4` (`vc=8, kr=8`) and 4-warp `float2` (`16`-halfwarp) `gdn_decode`:** regressed (`5.23x -> 5.03x` and `5.23x -> 5.10x`) because splitting a 32-lane warp across multiple `k`-rows or adding SMEM barrier reductions added latency vs 2-warp full-warp coalescing (`283 GB/s` in E2E). Reverted to 2-warp scalar.
- **`W8A8` (`torch._int_mm`) at `B=32`:** `0.18x–0.93x` (slower than `fp16` cuBLAS across all layer shapes due to activation quant overhead and un-tuned small-`M` `imma`). Kept `B > 4` activations in `fp16`.
- **`K_BLK=128` 256-thread `W8A16` WMMA & `B=1` 8-row / 4-warp-per-row GEMV:** `K_BLK=128` regressed `B=32` `lm_head` (`2.22 -> 2.72 ms`) due to $2\times$ SMEM `sOut` doubling and lower block concurrency; multi-warp GEMV regressed `B=1` `out`/`down` (`0.040 -> 0.062 ms`). Reverted both to `32x64` (`K_BLK=64`, 128 threads) and 4-row/128-thread GEMV.
- **`W4A16` (`uint4` `g128`/`g64` asymmetric) on `lm_head`:** dropped 256-step rollout `long_top1` to `0.9358` (`g128`, `kl_mean=1.72e-2`) and `0.9410` (`g64`, `kl_mean=1.40e-2`), failing the `>= 0.98` gate. Rejected; kept `W8A16 (g=128)` (`long_top1 = 0.99696`).
- **Per-row `int8` `W8A16` on LM head:** dropped `top1` to `0.9877` (`21/1712` mismatches). Switching to `group_size=128` restored `0.9936`–`0.9971`.
