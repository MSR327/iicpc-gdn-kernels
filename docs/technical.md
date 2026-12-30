# Gated DeltaNet kernels and backbone for Qwen3.5-0.8B

Track B, GPU Inference Optimisation. Srishanth (MSR327), solo.

## Problem
Make the five Gated DeltaNet kernels and the whole model fast on an NVIDIA L4, without the outputs leaving the organisers' tolerances.

## Results
I could not get an L4, so speed on the scoring GPU is not measured. These are speedups over the organisers' baseline from `evaluate.py`.

| Part | Tesla T4 | L40S |
|---|---|---|
| `conv1d_prefill` | 21.5x | 26.3x |
| `conv1d_decode` | 6.6x | 4.3x |
| `gdn_prefill` | 7.1x | 9.3x |
| `gdn_decode` | 5.5x | 4.8x |
| `gated_rmsnorm` | 8.8x | 6.1x |
| End to end | 8.32x | 6.20x |

Top-1 agreement on the development set is 0.9965 on T4 and 0.9977 on L40S (needs 0.98). Larger batches, up to B=64 and T=4096, score 0.994 to 1.0 on L40S. Peak memory at B=64, T=4096, 256 decode steps is 9.5 GB.

## What made the difference
- **The kernels alone were not enough.** Most of the runtime sits outside the five slots, so I replaced the backbone.
- **`gdn_prefill`** uses the chunkwise form with 64-token chunks, in CUDA with tensor cores and cuBLAS.
- **`gdn_decode`** picks one of two ways of dividing the work, depending on batch size.
- **Attention decode** scans only the filled part of the KV cache.
- **8-bit weights** are used only for selected decode layers at small batch sizes.

## What did not work
- A pure Triton `gdn_prefill` was slower than the baseline (0.21x to 0.37x) because registers spilled.
- `W4A16` on the output layer fell to about 0.94 top-1 in long rollouts, below the 0.98 bar.
- `W8A8` with `torch._int_mm` was slower than FP16.

## Reproduce
See `README.md`. Method sheets for each kernel are in `my_submission/docs/`, raw reports in `results/`.
