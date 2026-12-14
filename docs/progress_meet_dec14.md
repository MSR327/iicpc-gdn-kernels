# Progress Meet Cheat Sheet — Mon 14 Dec, 9:00 PM IST

## 1. Verified T4 (`sm_75`) Numbers (`v2` + Run 6)
Measured with the unmodified `evaluate.py` and `profile_slots.py` on Tesla T4:

| Kernel / Scenario | Baseline (T4) | Ours (T4) | Speedup | Correctness |
|---|---:|---:|---:|---|
| `conv1d_prefill` (`1x16384`) | 47.40 ms | 2.01 ms | **23.86x** (geomean) | `conv_state` exact `0.0`, `rel_l2 < 2e-5` |
| `gated_rmsnorm` (`262144` rows) | 9.41 ms | 0.78 ms | **8.95x** (geomean) | `rel_l2 < 1e-4` |
| `conv1d_decode` (`B=256`) | 1.11 ms | 0.13 ms | **6.59x** (geomean) | `conv_state` exact `0.0` |
| `gdn_decode` (`B=1` / `B=256`) | 0.089 ms / 11.39 ms | 0.013 ms / 2.55 ms | **5.23x** (geomean) | `state rel_l2 < 1e-6` |
| `gdn_prefill` (`1x4096`) | 19.14 ms | 49.58 ms | **0.37x** (WIP) | Passed 10/10 (`rel_l2 ~ 0.001`) |
| **E2E `decode_b1_ctx512`** (`SlotBackbone`) | 41.47 ms/step | 26.50 ms/step | **1.56x** | **98.89%** top-1 (`kl_mean = 0.000737`) |
| **E2E `decode_b32_ctx256`** (`SlotBackbone`) | 100.88 ms/step | 77.39 ms/step | **1.31x** | Passed `≥98%` gate |

## 2. Key Engineering Findings & Negative Results
- **Slot profiling (`profile_slots.py`):** In `SlotBackbone`, ~80–87% of remaining decode/prefill time is **outside** the 5 slots (projections, MLPs, `rmsnorm_zc`, Python launch overhead). Built `FastBackbone` (concatenated `qzba` / `qkv` / `gate_up`, precomputed RoPE, fused CUDA `rmsnorm_zc`, CUDA-graphed decode) — queued for T4 verification.
- **`gdn_prefill` negative result (`0.21x → 0.37x`):** Pure-Triton `[64, 128]` tiles + 16×16 `solve_tril` spilled registers heavily on Turing (`sm_75`, 65K regs/SM). Replaced `solve_tril` with cuBLAS FP16 `bmm` + single batched `solve_triangular`; profiling the remaining `_chunk_state_fwd_kernel` bottleneck next.
- **`D=256` `rmsnorm_zc` bug:** Full-attention `q_norm`/`k_norm` in Qwen3.5-0.8B use `head_dim = 256` (vs `128` for GDN heads), which caused `NaN`s until `rmsnorm_zc_kernel` was templated over `D = 128, 256, 1024`.

## 3. Questions for Tonight's Meet
1. **Deadline confirmation:** Rules page / calendar says **29 Dec 11:59 PM IST**, group message said **30 Dec** — which is the hard cut-off?
2. **Scoring GPU:** Confirmed **Colab T4 (`sm_75`)** in group chat — will the exact evaluation environment (PyTorch/CUDA version) be shared?
3. **Submission format:** Confirm where the final public GitHub repo link + 1-page PDFs + presentation are submitted.
