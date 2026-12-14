# IICPC Winter AI Hackathon'26 — Track B: GPU Inference Optimisation

Custom CUDA C++ (`kernels.cu`), WMMA Tensor-Core, and `Backbone` optimizations for **Qwen/Qwen3.5-0.8B** on **Tesla T4 (`sm_75`)**.

## Verified Results (Colab Tesla T4, `evaluate.py` non-`--quick`)

### Part 1: Five Kernel Slots (**8.30x** geomean across 5 slots)
| Kernel | Status | Speedup | Benchmark Timings | Accuracy |
|---|---|---:|---|---|
| `conv1d_prefill` | 10/10 PASS | **22.65x** | `1x4096`: 0.5120 ms · `4x2048`: 1.0527 ms · `1x16384`: 2.1028 ms | `rel_l2 = 0.0` |
| `conv1d_decode` | 11/11 PASS | **6.52x** | `B=1`: 0.0048 ms · `B=32`: 0.0205 ms · `B=256`: 0.1332 ms | `rel_l2 = 0.0` |
| `gdn_prefill` | 10/10 PASS | **5.82x** | `1x4096`: 3.6668 ms · `4x2048`: 7.4486 ms · `1x16384`: 14.0589 ms | `rel_l2 <= 1.47e-3` |
| `gdn_decode` | 11/11 PASS | **5.20x** | `B=1`: 0.0129 ms · `B=32`: 0.3239 ms · `B=256`: 2.5457 ms | `rel_l2 <= 1.3e-4` |
| `gated_rmsnorm` | 16/16 PASS | **8.83x** | `16`: 0.0044 ms · `4096`: 0.0176 ms · `65536`: 0.2022 ms · `262144`: 0.7825 ms | `rel_l2 <= 9.6e-6` |

### Part 2: End-to-End Pipeline (**7.69x** geomean, **0.9971** Top-1)
- **Correctness (`dev_test_set.json`):** Tie-aware top-1 agreement **0.9971** over 1,712 positions (5 mismatches; strict 0.9737), KL mean **6.64e-04** (`kl <= 1e-2`, `top1 >= 0.98`) -> **PASS**.
- `prefill_b1_t4096`: `2713.09 ms -> 376.07 ms` (**7.22x**)
- `prefill_b8_t512`: `2287.94 ms -> 308.72 ms` (**7.42x**)
- `decode_b1_ctx512`: `42.49 ms -> 4.03 ms` (**10.51x**)
- `decode_b32_ctx256`: `97.21 ms -> 15.62 ms` (**6.22x**)

## Structure
- `starter_kit/gdn_kernel_challenge/`: Unmodified organizers' starter kit (`gdnbench/`, `evaluate.py`, `profile_slots.py`, `data/`, `GDN_Kernel_Challenge.pdf`).
- `my_submission/`: Complete submission package:
  - `solution.py`: Kernel wrappers (`_lib` CUDA loader) and `Backbone` entrypoint.
  - `kernels.cu`: Custom CUDA C++ & WMMA kernels (`conv1d_*`, `gdn_decode`, `gated_rmsnorm`, `tri_inv_64`, `chunk_fwd_h_wmma`, `fused_prep_decay_64`, `gqa_flash_decode`, `w8a16_gemv_g128`, `add_rmsnorm_zc_fp16`, `swiglu_fp16`, etc.).
  - `gdn_prefill.py`: Chunkwise-parallel GDN prefill orchestrator (`CHUNK=64`, pure CUDA + cuBLAS).
  - `backbone_opt.py`: `FastBackbone` with FP16 Tensor-Core projections, fused FP16 residual stream, Split-K GQA Flash-Decoding, bounded LRU CUDA Graph capture, OOM-safe prefill chunking, and `group_size=128` `W8A16` decode GEMV (`B <= 4`).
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
