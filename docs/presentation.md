# Track B Presentation (`Qwen/Qwen3.5-0.8B`, scored on NVIDIA L4 `sm_89`)

## 1. Why the five kernels are not enough
The five slots are a small part of end-to-end runtime, so the backbone is replaced: packed `fp16` projections, fused elementwise kernels, CUDA-graph decode, split-K attention decode and selective W8A16.

## 2. Results
L4 speed was not measured (no L4 was available). `evaluate.py` end to end: 8.32x on a T4, 6.06x on an L40S. Correctness (official `evaluate.py`, L40S): all kernel cases pass, top-1 0.9977, KL mean 7.43e-04. Worst-case memory 9.5 GB peak allocated.

## 3. Current designs
- `gdn_prefill`: chunkwise form, 64-token chunks; scaled copies of the key are formed in shared memory instead of stored; recurrence grid widens when `B*H <= 32`.
- `gdn_decode`: two work divisions chosen by batch size (split-K for `B < 16`, `float4` state access for `B >= 16`).
- Attention decode: 4-warp split-K scan of the filled cache only.

The sections below record how the design was reached. Their timings are from a Tesla T4, an earlier test GPU.

## 4. Optimisation history (T4)
1. **Baseline `SlotBackbone` + v2/v3 kernels (`bf16` linears):** `1.73x` E2E geomean (`top1 = 0.9907`).
2. **Concatenated projections (`qzba, qkv, gate_up`) + CUDA Graphs + FP16 Tensor Cores (`sm_75` has no native BF16 tensor cores):** jumped to `4.28x` E2E (`prefill` 3.88x, `decode_b1` 5.22x, `top1 = 0.9982`).
3. **OOM hardening + FP16 KV cache (`max_len` cache reuse, LRU graph eviction, batch/MLP chunking):** `4.26x` E2E, `top1 = 0.9988`, `(64, 4096, 4352)` stress pass (`12.06 GB` peak).
4. **Pure-CUDA + WMMA `gdn_prefill` (`tri_inv_64` + `chunk_fwd_h_wmma` + `fused_prep_decay_64` + cuBLAS `baddbmm_`):** `gdn_prefill` `1.10x -> 5.82x`; E2E jumped to `5.55x` (`prefill` `6.42x`, `top1 = 1.0000`, 0 mismatches).
5. **FP16 residual stream + fused `add_rmsnorm_zc_fp16` / `swiglu_fp16` + zero-copy GDN decode + Split-K GQA Flash-Decoding (`0..pos` scan, no mask):** E2E jumped to `6.80x` (`decode_b1` `6.14x`, `decode_b32` `6.14x`, `top1 = 1.0000`, 0 mismatches).
6. **Group-128 `W8A16` quantized GEMV (`B <= 4`, cutting LM head `3.13 ms -> 1.07 ms`):** E2E reached `7.69x` (`decode_b1` `4.03 ms`, `top1 = 0.9971`).
7. **WMMA `tri_inv_64` + `V_BLOCK=64` `chunk_fwd_h_wmma` (`grid=(2,BH)`):** `gdn_prefill` jumped `5.82x -> 7.38x` (`1x4096`: `3.67 -> 3.17 ms`, `1x16384`: `14.06 -> 12.36 ms`).
8. **Zero-copy `qzba` prefill fusion + selective `B<=32` `W8A16` WMMA (`__byte_perm` + `32x64`):** E2E reached `8.69x` (`decode_b32` `13.93 ms`).
9. **Fused SMEM `fused_kkt_tri_inv_64` + `fused_causal_qk_64` (`gdn_prefill` `2.96 / 6.16 / 11.59 ms`) & FP16 `lm_head` at `B>4`:** Eliminated `A_raw`/`qk_raw` HBM R/W and `37.5%` upper-triangle FLOPs (`gdn_prefill` quick **8.51x**; non-`--quick` **7.36x**), while restoring dev `top1` from `0.9930` to **0.9965** (`B=32` rollout **0.99854**) and E2E **8.18x** (`prefill` `329.4 ms` / `307.2 ms`, `decode_b1` `4.06 ms`, `decode_b32` `14.75 ms`).

## 5. Negative results
- **Pure-Triton `[64, 128]` `gdn_prefill` with loop-based `_solve_tril`:** `0.21x–0.37x` due to register spilling on Turing (`65K` regs/SM) and slow scalar `tl.load` loops; fixed via CUDA SMEM block inversion `tri_inv_64` + WMMA `chunk_fwd_h_wmma`.
- **Single `[64, 128]` `tl.dot` in Triton `_fwd_h_v2`:** `19.9–30.9 ms` (`4x` slower than split `64+64` tiles) due to SMEM/register spills on `sm_75`.
- **`float4` (`vc=8, kr=8`), 4-warp `float2`, and 4-warp scalar `gdn_decode`:** All three regressed on raw submission latency (`2.54 -> 2.65`, `2.60`, and `2.59 ms` at `B=256`; `0.0130 -> 0.0134 ms` at `B=1`) due to warp coalescing splits or 4-warp SMEM reduction overhead. Kept unified 2-warp full-warp coalescing (`gdn_decode_kernel_impl`).
- **`W8A8` (`torch._int_mm`) at `B=32`:** `0.18x–0.93x` (slower than `fp16` cuBLAS across all layer shapes due to activation quant overhead and un-tuned small-`M` `imma`). Kept `B > 4` activations in `fp16`.
- **`K_BLK=128` 256-thread `W8A16` WMMA & `B=1` 8-row / 4-warp-per-row GEMV:** `K_BLK=128` regressed `B=32` `lm_head` (`2.22 -> 2.72 ms`) due to $2\times$ SMEM `sOut` doubling and lower block concurrency; multi-warp GEMV regressed `B=1` `out`/`down` (`0.040 -> 0.062 ms`). Reverted both to `32x64` (`K_BLK=64`, 128 threads) and 4-row/128-thread GEMV.
- **`W4A16` (`uint4` `g128`/`g64` asymmetric) on `lm_head`:** dropped 256-step rollout `long_top1` to `0.9358` (`g128`, `kl_mean=1.72e-2`) and `0.9410` (`g64`, `kl_mean=1.40e-2`), failing the `>= 0.98` gate. Rejected; kept `W8A16 (g=128)` (`long_top1 = 0.99696`).
- **Per-row `int8` `W8A16` on LM head:** dropped `top1` to `0.9877` (`21/1712` mismatches). Switching to `group_size=128` restored `0.9936`–`0.9971`.
