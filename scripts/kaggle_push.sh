#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAGGLE="$REPO_ROOT/.venv_kaggle/bin/kaggle"
STAGE_DIR="/tmp/iicpc_kaggle_dataset"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

cp -r "$REPO_ROOT/starter_kit/gdn_kernel_challenge" "$STAGE_DIR/gdn_kernel_challenge"
cp -r "$REPO_ROOT/my_submission" "$STAGE_DIR/my_submission"
rm -rf "$STAGE_DIR/my_submission/.build" "$STAGE_DIR/my_submission/__pycache__"

cat > "$STAGE_DIR/dataset-metadata.json" <<'EOF'
{
  "title": "iicpc-gdn-kernels-code",
  "id": "srishnth/iicpc-gdn-kernels-code",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
EOF

echo "=== Uploading dataset to Kaggle ==="
if "$KAGGLE" datasets status srishnth/iicpc-gdn-kernels-code >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$STAGE_DIR" -m "Update kernels $(date +%H:%M:%S)" --dir-mode zip
else
  "$KAGGLE" datasets create -p "$STAGE_DIR" --dir-mode zip
fi

echo "=== Waiting 5s for dataset indexing ==="
sleep 5

echo "=== Pushing Kaggle GPU kernel ==="
"$KAGGLE" kernels push -p "$REPO_ROOT/kaggle_runner/kernel"
"$KAGGLE" kernels status srishnth/iicpc-gdn-t4-runner
