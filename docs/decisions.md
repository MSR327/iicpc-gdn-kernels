# Decisions Log

Format: `YYYY-MM-DD | Decision | Why`

- 2026-12-14 | Keep `starter_kit/gdn_kernel_challenge/` unmodified | Organizers evaluate `my_submission/` against their own copy of `gdnbench/` and `evaluate.py`.
- 2026-12-14 | Use `evaluate.py` and `profile_slots.py` from starter kit as Phase 1 harness | Built-in harness already implements L2/max-rel checks, L2-flushed CUDA-event timing, and paired e2e top-1/KL evaluation.
- 2026-12-14 | Target `v0` baseline numbers on Colab/Kaggle T4 before 9 PM IST progress meet | Need baseline per-kernel timings, slot profile, and e2e numbers before starting kernel optimizations.
- 2026-12-14 | Implement Phase 2 (`gated_rmsnorm`, `conv1d_decode`, `conv1d_prefill`) and Phase 3 (`gdn_decode`) in CUDA C++ (`my_submission/kernels.cu`) | Zero Triton JIT cold-start overhead, 64-bit vectorized `uint2` bf16 I/O, and split-K register-resident `S` update in `gdn_decode` (1x global read + 1x global write of `S`).
- 2026-12-14 | Run 2 (`v2`) T4 results: `conv1d_prefill` 21.02x, `gated_rmsnorm` 8.72x, `conv1d_decode` 6.48x, `gdn_decode` 5.19x, e2e `decode_b1` 1.56x, top-1 98.89% | Validated all 4 kernels and `SlotBackbone`; `profile_slots.py` showed ~80% of remaining runtime is outside the 5 slots.
- 2026-12-14 | Negative result (Run 3/4): pure-Triton `gdn_prefill` with `[64,128]` tiles & 16x16 `solve_tril` ran at 0.21x–0.37x despite passing 100% correctness (`rel_l2 ~ 0.001`) | Register spilling on T4 (`sm_75`, 65K regs/SM) and slow scalar-looped 16x16 `tl.load` in `_solve_tril`. Switched `A`/`attn` to cuBLAS FP16 `bmm` + single batched `solve_triangular` + `num_warps=8` in `_chunk_state_fwd_kernel`.
- 2026-12-14 | Bugfix (Run 6 -> Run 8): `FastBackbone` hit `NaN` because full-attention `q_norm`/`k_norm` have `head_dim=256`, which fell through to `D=128` in `rmsnorm_zc_launch` | Templated `rmsnorm_zc_kernel<D, THREADS>` over `D=128, 256, 1024`; switched `__expf` to IEEE `expf` in `silu` for tighter top-1 margin.
- 2026-12-14 | Confirmed scoring GPU is Google Colab T4 (`sm_75`) via admin reply | Aligns 1:1 with our Kaggle T4 (`sm_75`) testbed; focus all FP16 tensor-core & tile autotuning on Turing `sm_75`.
- 2026-12-15 | `v3` Colab T4 milestone: all 5 kernels >1x (`conv1d_prefill` 23.86x, `gated_rmsnorm` 8.95x, `conv1d_decode` 6.59x, `gdn_decode` 5.23x, `gdn_prefill` 1.23x) + `FastBackbone` e2e `1.73x` (`decode_b1` 4.93x, `decode_b32` 1.49x, `prefill` 1.10x, top-1 99.07%) | Autotuned `V_BLOCK=16/32` + zero-copy `uw` fixed `gdn_prefill`; CUDA-graphed `FastBackbone` cut `decode_b1` from 43.5ms to 8.8ms.
- 2026-12-15 | Switch `FastBackbone` `F.linear` projections & SDPA to `fp16` on T4 (`sm_75`) | T4 lacks native BF16 tensor cores (falls back to slow SIMT); FP16 uses 65 TFLOPS Turing Tensor Cores with 10-bit mantissa.
