# IICPC Winter AI Hackathon'26 — Track B: GPU Inference Optimisation

Optimizing Qwen3.5-0.8B Gated DeltaNet kernels (`conv1d_prefill`, `conv1d_decode`, `gdn_prefill`, `gdn_decode`, `gated_rmsnorm`) and end-to-end inference pipeline.

## Structure
- `starter_kit/gdn_kernel_challenge/`: Unmodified organizers' starter kit (`gdnbench/`, `evaluate.py`, `profile_slots.py`, `data/`, `examples/`, `GDN_Kernel_Challenge.pdf`).
- `my_submission/`: Submission directory (`solution.py`, custom `.cu` / Triton helpers, and `docs/<kernel>.pdf` + `docs/backbone.pdf`).
- `docs/decisions.md`: Engineering & optimization decision log.
- `notebooks/run_t4.ipynb`: Colab / Kaggle T4 runner for baseline, profiling, and submission evaluation.
- `scripts/run_baseline.sh`: Shell script to run baseline evaluation and slot profiling on a CUDA GPU.

## Quick Run (on CUDA GPU)
```bash
cd starter_kit/gdn_kernel_challenge
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B
python evaluate.py --baseline --out ../../results/baseline_score.json
python profile_slots.py
python evaluate.py ../../my_submission --out ../../results/score.json
```

## Credits & References
- Organizers' starter kit (`gdnbench/`, `reference.py`)
- Yang, Kautz, Hatamizadeh — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025, arXiv:2412.06464)
- `flash-linear-attention` (reference GDN Triton kernels)
- Tri Dao's `causal-conv1d` (reference causal conv1d patterns)
