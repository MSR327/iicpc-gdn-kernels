#!/usr/bin/env bash
# Run the L4 checks on any Linux machine with an NVIDIA L4 and nvcc (Lightning AI, Colab, a cloud VM).
# Usage: bash scripts/run_l4.sh            (ALLOW_ANY_GPU=1 to try the script on another GPU)
# Results land in results/l4_direct/ and in l4_results.tar.gz at the repo root.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "GPU: $GPU"
if [[ "$GPU" != *L4 && "${ALLOW_ANY_GPU:-0}" != 1 ]]; then
  echo "Not an L4, stopping. Numbers from another GPU do not count." >&2
  exit 1
fi
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit first." >&2; exit 1; }

python3 -m pip install -q torch==2.14.0 safetensors huggingface_hub
python3 -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3.5-0.8B')"

OUT="$ROOT/results/l4_direct"
mkdir -p "$OUT"
printf '%s\n' "$GPU" > "$OUT/gpu.txt"
cd "$ROOT/starter_kit/gdn_kernel_challenge"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
SUB="$ROOT/my_submission"

python3 evaluate.py "$SUB" --out "$OUT/eval_v7.json" 2>&1 | tee "$OUT/eval_v7.log"
python3 "$ROOT/scripts/l4_score_bench.py" "$SUB" --skip-baseline-e2e --out "$OUT/score_v7.json" 2>&1 | tee "$OUT/score_v7.log"
python3 "$ROOT/scripts/stress.py" "$SUB" --out "$OUT/stress_v7.json" 2>&1 | tee "$OUT/stress_v7.log"

tar -czf "$ROOT/l4_results.tar.gz" -C "$ROOT/results" l4_direct
echo "Done: $ROOT/l4_results.tar.gz"
