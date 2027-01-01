# Gated DeltaNet kernels and backbone for Qwen3.5-0.8B

IICPC Winter AI Hackathon, GPU optimisation track. Mallareddy Gari Sri Shanth Reddy, IIT Kharagpur.

**Speed on the L4 is not measured.** I could not get one. All numbers below are from a Tesla T4 and an L40S.

## Results (speedup over the organisers' baseline, `evaluate.py`)

| Part | T4 | L40S |
|---|---|---|
| `conv1d_prefill` | 21.5x | 26.4x |
| `conv1d_decode` | 6.6x | 4.3x |
| `gdn_prefill` | 7.1x | 8.3x |
| `gdn_decode` | 5.5x | 4.8x |
| `gated_rmsnorm` | 8.8x | 6.1x |
| End to end | 8.32x | 6.06x |

Correctness: all kernel cases pass. Top-1 agreement is 0.9965 (T4) and 0.9977 (L40S), above the 0.98 limit, and 0.994 to 1.0 on larger batches up to B=64, T=4096 (L40S). Peak memory is 9.5 GB in the worst case.

## Design
- **Own backbone.** Most of the time is spent outside the five kernel slots, so packed FP16 projections, fused elementwise kernels and CUDA Graph decode gave the end-to-end gain.
- **`gdn_prefill`.** Chunkwise form with 64-token chunks: the state recurrence runs once per chunk on tensor cores instead of once per token.
- **`gdn_decode`.** The state update stays in registers, with one read and one write of the state; the work is divided differently for small and large batches.
- **Attention decode.** Only the filled part of the KV cache is scanned.
- **8-bit weights** only where they paid off: some decode layers at small batch sizes.

## What did not work
- Pure Triton `gdn_prefill`: slower than the baseline (0.21x to 0.37x), registers spilled.
- 4-bit weights on the output layer: top-1 fell to about 0.94 on long rollouts.
- `W8A8` with `torch._int_mm`: slower than FP16.

Run steps are in `README.md`, per-kernel sheets in `my_submission/docs/`, raw reports in `results/`.
