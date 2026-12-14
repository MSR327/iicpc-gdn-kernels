# Decisions Log

Format: `YYYY-MM-DD | Decision | Why`

- 2026-12-14 | Keep `starter_kit/gdn_kernel_challenge/` unmodified | Organizers evaluate `my_submission/` against their own copy of `gdnbench/` and `evaluate.py`.
- 2026-12-14 | Use `evaluate.py` and `profile_slots.py` from starter kit as Phase 1 harness | Built-in harness already implements L2/max-rel checks, L2-flushed CUDA-event timing, and paired e2e top-1/KL evaluation.
- 2026-12-14 | Target `v0` baseline numbers on Colab/Kaggle T4 before 9 PM IST progress meet | Need baseline per-kernel timings, slot profile, and e2e numbers before starting kernel optimizations.
