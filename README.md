# IICPC Winter AI Hackathon'26 — Track B: GPU Inference Optimisation

Custom CUDA C++ (`kernels.cu`), WMMA Tensor-Core, and `Backbone` optimizations for **Qwen/Qwen3.5-0.8B** on **Tesla T4 (`sm_75`)**.

## Verified Results (Colab Tesla T4, `evaluate.py` non-`--quick`)

### Part 1: Five Kernel Slots (**8.61x** geomean across 5 slots)
| Kernel | Status | Speedup | Benchmark Timings | Accuracy |
|---|---|---:|---|---|
| `conv1d_prefill` | 10/10 PASS | **22.26x** | `1x4096`: 0.5132 ms · `4x2048`: 1.0740 ms · `1x16384`: 2.1622 ms | `rel_l2 = 0.0` |
| `conv1d_decode` | 11/11 PASS | **6.35x** | `B=1`: 0.0053 ms · `B=32`: 0.0205 ms · `B=256`: 0.1333 ms | `rel_l2 = 0.0` |
| `gdn_prefill` | 10/10 PASS | **7.36x** | `1x4096`: 2.9610 ms · `4x2048`: 6.1552 ms · `1x16384`: 11.5917 ms | `rel_l2 <= 1.89e-3` |
| `gdn_decode` | 11/11 PASS | **5.16x** | `B=1`: 0.0131 ms · `B=32`: 0.3244 ms · `B=256`: 2.5429 ms | `rel_l2 <= 1.27e-5` |
| `gated_rmsnorm` | 16/16 PASS | **8.80x** | `16`: 0.0046 ms · `4096`: 0.0180 ms · `65536`: 0.2023 ms · `262144`: 0.7823 ms | `rel_l2 <= 9.62e-6` |

### Part 2: End-to-End Pipeline (**8.18x** geomean, **0.9965** Top-1)
- **Correctness (`dev_test_set.json`):** Tie-aware top-1 agreement **0.9965** over 1,712 positions (6 mismatches; strict 0.9737), KL mean **7.56e-04** (`kl <= 1e-2`, `top1 >= 0.98`) -> **PASS**.
- **Adversarial & Rollout Audits:** `B=32, T=256+64` rollout on `eval_tokens.json`: **0.99854** (`3/2048` mismatches); odd/boundary shapes (`T=1..4096`, `B=1..16`) & graph LRU eviction pass; `(64, 4096, max_len=4352)` peak = `11,252 MB`.
- `prefill_b1_t4096`: `2548.44 ms -> 329.38 ms` (**7.86x**)
- `prefill_b8_t512`: `2393.60 ms -> 307.17 ms` (**7.81x**)
- `decode_b1_ctx512`: `44.07 ms -> 4.06 ms` (**10.82x**)
- `decode_b32_ctx256`: `99.34 ms -> 14.75 ms` (**6.74x**)

## Structure
- `starter_kit/gdn_kernel_challenge/`: Unmodified organizers' starter kit (`gdnbench/`, `evaluate.py`, `profile_slots.py`, `data/`, `GDN_Kernel_Challenge.pdf`).
- `my_submission/`: Complete submission package:
  - `solution.py`: Kernel wrappers (`_lib` CUDA loader) and `Backbone` entrypoint.
  - `kernels.cu`: Custom CUDA C++ & WMMA kernels (`conv1d_*`, `gdn_decode_kernel_impl`, `gated_rmsnorm`, `fused_kkt_tri_inv_64`, `V_BLOCK=64` `chunk_fwd_h_wmma`, `fused_causal_qk_64`, `fused_prep_decay_64[_qzba]`, `cast_transpose_gated_rmsnorm_fp16`, `gqa_flash_decode`, `w8a16_gemv_g128`, `w8a16_wmma_g128`, `add_rmsnorm_zc_fp16`, `swiglu_fp16`, etc.).
  - `gdn_prefill.py`: Chunkwise-parallel GDN prefill orchestrator (`CHUNK=64`, pure CUDA + cuBLAS).
  - `backbone_opt.py`: `FastBackbone` with FP16 Tensor-Core projections, zero-copy `qzba` prefill & decode chains, fused FP16 residual stream, Split-K GQA Flash-Decoding, bounded LRU CUDA Graph capture, OOM-safe prefill chunking, and selective `group_size=128` `W8A16` decode (`B <= 4` GEMV including LM head; `4 < B <= 32` `qzba`/`gate_up` WMMA).
  - `docs/*.pdf`: One-page PDF method sheets for all 5 kernels (`conv1d_prefill.pdf`, `conv1d_decode.pdf`, `gdn_prefill.pdf`, `gdn_decode.pdf`, `gated_rmsnorm.pdf`) + `backbone.pdf`.
- `docs/`: `decisions.md`, `presentation.md`, `progress_meet_dec14.md`, and LaTeX `.tex` sources (`docs/tex/`).
- `results/colab_final/score.json`: Saved full non-`--quick` Colab T4 evaluation report.

## Clean Run Reproduction (on CUDA GPU)
```bash
cd starter_kit/gdn_kernel_challenge
pip install -r requirements.txt
hf download Qwen/Qwen3.5-0.8B
python3 evaluate.py ../../my_submission --out ../../results/colab_final/score.json
python3 profile_slots.py ../../my_submission
```

## Provenance & Credits
- All kernels and backbone optimizations in `my_submission/` were authored during the hackathon (after 1 Dec 2026) specifically for `starter_kit/gdn_kernel_challenge/`. No pre-1 Dec project code is reused.
- Organizers' starter kit (`gdnbench/`, `reference.py`)
- Yang, Kautz, Hatamizadeh — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025, arXiv:2412.06464)
- `flash-linear-attention` (algorithmic reference for chunkwise WY form and `solve_tril` block inversion)
- Tri Dao's `causal-conv1d` (algorithmic reference for causal Conv1D patterns)
