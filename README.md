# IICPC Winter AI Hackathon'26 — Track B: GPU Inference Optimisation

Custom CUDA C++ (`kernels.cu`), WMMA Tensor-Core kernels and a `Backbone` for **Qwen/Qwen3.5-0.8B**, scored on **NVIDIA L4 (`sm_89`)**.

## Results

Speed on the scoring GPU (L4) has not been measured: no L4 was available. On a Tesla T4, `evaluate.py` gives 8.32x end to end on `dev_test_set.json` (`results/t4_v7/eval_v7.json`); per-kernel T4 and L40S timings on the scoring shapes are in the write-ups.

Correctness and memory were checked on an NVIDIA L40S (same `sm_89` architecture, `torch==2.14.0`, CUDA 13.0):

- Official `evaluate.py`: all five kernels pass every case, including the recorded real activations; end-to-end top-1 agreement 0.9977 on `dev_test_set.json` (4 of 1,712 positions differ, KL mean 7.43e-04). Report: `results/l40s/eval_v7_l40s.json`.
- Batches larger than the development set, up to B=64, T=4096: top-1 agreement 0.994 to 1.0 in every case (`scripts/check_large.py`, report `results/l40s/check_large_l40s.json`).
- Worst case (B=64, T=4096, 256 decode steps): 9.5 GB peak allocated. Report: `results/l40s/stress_v7_l40s.json`.

L40S timings are not the score: it is a faster GPU than the L4.

## Structure
- `starter_kit/gdn_kernel_challenge/`: Unmodified organizers' starter kit (`gdnbench/`, `evaluate.py`, `profile_slots.py`, `data/`, `GDN_Kernel_Challenge.pdf`).
- `my_submission/`: Complete submission package:
  - `solution.py`: Kernel wrappers (`_lib` CUDA loader) and `Backbone` entrypoint.
  - `kernels.cu`: Custom CUDA C++ & WMMA kernels (`conv1d_*`, `gdn_decode_kernel_impl`, `gated_rmsnorm`, `fused_kkt_tri_inv_64`, `chunk_fwd_h_wmma` (32 or 64 value columns by `BH`), `fused_causal_qk_64`, `fused_prep_decay_64[_qzba]`, `cast_transpose_gated_rmsnorm_fp16`, `gqa_flash_decode`, `w8a16_gemv_g128`, `w8a16_wmma_g128`, `add_rmsnorm_zc_fp16`, `swiglu_fp16`, etc.).
  - `gdn_prefill.py`: Chunkwise-parallel GDN prefill orchestrator (`CHUNK=64`, pure CUDA + cuBLAS).
  - `backbone_opt.py`: `FastBackbone` with FP16 Tensor-Core projections, zero-copy `qzba` prefill & decode chains, fused FP16 residual stream, Split-K GQA Flash-Decoding, bounded LRU CUDA Graph capture, OOM-safe prefill chunking, and selective `group_size=128` `W8A16` decode (`B <= 4` GEMV including LM head; `4 < B <= 32` `qzba`/`gate_up` WMMA).
  - `docs/*.pdf`: One-page PDF method sheets for all 5 kernels (`conv1d_prefill.pdf`, `conv1d_decode.pdf`, `gdn_prefill.pdf`, `gdn_decode.pdf`, `gated_rmsnorm.pdf`) + `backbone.pdf`.
- `docs/`: `decisions.md`, `presentation.md`, `progress_meet_dec14.md`, and LaTeX `.tex` sources (`docs/tex/`).
- `results/colab_final/score.json`: Saved full non-`--quick` Colab T4 evaluation report.

## Reproduction (on a CUDA GPU)
```bash
cd starter_kit/gdn_kernel_challenge
pip install -r requirements.txt
hf download Qwen/Qwen3.5-0.8B
python3 evaluate.py ../../my_submission --out score.json
```
Or on Modal: `modal run scripts/modal_eval.py --args "my_submission"` (L4 by default).

## Provenance & Credits
- All kernels and backbone optimizations in `my_submission/` were authored during the hackathon (after 1 Dec 2026) specifically for `starter_kit/gdn_kernel_challenge/`. No pre-1 Dec project code is reused.
- Organizers' starter kit (`gdnbench/`, `reference.py`)
- Yang, Kautz, Hatamizadeh — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025, arXiv:2412.06464)
- `flash-linear-attention` (algorithmic reference for chunkwise WY form and `solve_tril` block inversion)
- Tri Dao's `causal-conv1d` (algorithmic reference for causal Conv1D patterns)
