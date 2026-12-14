#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="$REPO_ROOT/starter_kit/gdn_kernel_challenge"
RESULTS_DIR="$REPO_ROOT/results"

mkdir -p "$RESULTS_DIR"
cd "$BENCH_DIR"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

echo "=== Installing requirements ==="
pip install -q -r requirements.txt

echo "=== Downloading Qwen/Qwen3.5-0.8B (if not cached) ==="
huggingface-cli download Qwen/Qwen3.5-0.8B

echo "=== Running Baseline Evaluation ==="
python evaluate.py --baseline --out "$RESULTS_DIR/baseline_score.json"

echo "=== Profiling Slots ==="
python profile_slots.py | tee "$RESULTS_DIR/profile_slots_baseline.txt"

echo "Done! Results saved to $RESULTS_DIR"
