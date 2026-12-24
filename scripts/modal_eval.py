import os
import pathlib
import subprocess
import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
STARTER_DIR = REPO / "starter_kit" / "gdn_kernel_challenge"
SUBMISSION_DIR = REPO / "my_submission"
OUT_DIR = REPO / "results" / "modal"
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")  # includes nvcc
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/models/hf"})
    .add_local_dir(STARTER_DIR, "/root/handout", ignore=["**/__pycache__", "**/.build", "**/score*.json"])
    .add_local_dir(SUBMISSION_DIR, "/root/handout/my_submission", ignore=["**/__pycache__", "**/.build", "**/score*.json"])
    .add_local_dir(HERE, "/root/handout/l4_scripts", ignore=["**/__pycache__"])
)

weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
app = modal.App("gdn-eval", image=image)


@app.function(gpu=GPU_TYPE, volumes={"/models": weights}, timeout=1800)
def evaluate(args: str, script: str = "evaluate.py", out_name: str = "score_modal.json") -> str:
    import os
    import shutil
    from huggingface_hub import snapshot_download

    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=True)
    snapshot_download("Qwen/Qwen3.5-0.8B")  # downloaded once, then cached in the volume
    weights.commit()
    cmd = f"python -u {script} {args} --out /tmp/score.json"
    print(f"[modal] running: {cmd}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root/handout"}
    subprocess.run(cmd, shell=True, cwd="/root/handout", env=env, check=True)
    os.makedirs("/models/results", exist_ok=True)
    shutil.copy("/tmp/score.json", f"/models/results/{out_name}")
    weights.commit()
    print(f"[modal] saved /models/results/{out_name}", flush=True)
    return open("/tmp/score.json").read()


@app.local_entrypoint()
def main(args: str = "my_submission --quick", script: str = "evaluate.py", out: str = "score_modal.json"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / out
    out_path.write_text(evaluate.remote(args, script, out))
    print(f"report: {out_path}")
