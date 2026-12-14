import json
import os
import shutil
import subprocess
import sys

WORK_DIR = "/kaggle/working/work"


def find_input_dir():
    candidates = [
        "/kaggle/input/iicpc-gdn-kernels-code",
        "/kaggle/input/datasets/srishnth/iicpc-gdn-kernels-code",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    for root, dirs, _ in os.walk("/kaggle/input"):
        if "gdn_kernel_challenge" in dirs:
            return root
    raise FileNotFoundError(f"Dataset not found under /kaggle/input: {os.listdir('/kaggle/input')}")


def run(cmd, cwd=None, check=True):
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, text=True)
    if check and res.returncode != 0:
        print(f"!!! Command failed with code {res.returncode}", flush=True)
    return res.returncode


def main():
    run(["nvidia-smi"], check=False)

    import torch
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Device: {torch.cuda.get_device_name(0)}", flush=True)

    input_dir = find_input_dir()
    print(f"Found dataset at: {input_dir}", flush=True)
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    shutil.copytree(input_dir, WORK_DIR)

    bench_dir = os.path.join(WORK_DIR, "gdn_kernel_challenge")
    sub_dir = os.path.join(WORK_DIR, "my_submission")

    # Install only missing lightweight packages (keep Kaggle's preinstalled torch)
    run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub"], check=False)

    # Download Qwen/Qwen3.5-0.8B
    from huggingface_hub import snapshot_download
    model_path = snapshot_download("Qwen/Qwen3.5-0.8B")
    os.environ["GDN_MODEL_PATH"] = model_path
    print(f"Model cached at: {model_path}", flush=True)

    # Fast test of gdn_prefill kernel (correctness + timing)
    rc = run(
        [sys.executable, "evaluate.py", sub_dir, "--slots", "gdn_prefill", "--kernels-only", "--out", "/kaggle/working/score.json"],
        cwd=bench_dir,
        check=False,
    )

    if os.path.exists("/kaggle/working/score.json"):
        with open("/kaggle/working/score.json") as f:
            data = json.load(f)
        print("\n=== SCORE SUMMARY ===", flush=True)
        print(json.dumps(data.get("summary", data), indent=2)[:4000], flush=True)

    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
