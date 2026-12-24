"""One resumable GPU job. Code and the step list are read from the Modal Volume when it starts, so
experiments can be added while it waits in the queue (see build_job.py).

    modal run --detach scripts/modal_job.py                    # L4
    MODAL_GPU=L40S modal run --detach scripts/modal_job.py     # debugging stand-in, not scoring numbers

Results: results/job_<gpu>/ on the volume. A step with a saved result is skipped after a restart.
"""
import json
import os
import pathlib
import shutil
import subprocess
import time

import modal

GPU_TYPE = os.environ.get("MODAL_GPU", "L4")
BUDGET_S, TIMEOUT_S = 5000, 5400

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/models/hf", "GPU_TYPE": GPU_TYPE})
)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
app = modal.App("gdn-job", image=image)


@app.function(gpu=GPU_TYPE, volumes={"/models": weights}, timeout=TIMEOUT_S,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_job():
    from huggingface_hub import snapshot_download

    start = time.time()
    out = pathlib.Path("/models/results") / ("job_" + os.environ["GPU_TYPE"].lower())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gpu.txt").write_text(
        subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True))
    snapshot_download("Qwen/Qwen3.5-0.8B")
    weights.commit()

    tried = set()
    while time.time() - start < BUDGET_S:
        weights.reload()
        plan = json.loads(pathlib.Path("/models/job/plan.json").read_text())
        todo = [s for s in plan if s["name"] not in tried and not (out / f"{s['name']}.ok").exists()]
        if not todo:
            break
        step = todo[0]
        tried.add(step["name"])
        # Run from a local copy so compiled kernels are never written to the volume.
        work = pathlib.Path("/tmp/job")
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree("/models/job", work)
        handout = work / "handout"
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(handout)}
        result, log_path = work / "result.json", work / "step.log"
        with open(log_path, "w") as log:
            try:
                rc = subprocess.run(["python", "-u", *step["cmd"], "--out", str(result)], cwd=handout, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        shutil.copy(log_path, out / f"{step['name']}.log")
        if result.exists():
            shutil.copy(result, out / f"{step['name']}.json")
        if rc == 0:
            (out / f"{step['name']}.ok").write_text("")
        print(step["name"], "exit", rc, f"{time.time() - start:.0f}s", flush=True)
        weights.commit()


@app.local_entrypoint()
def main():
    print("queued", run_job.spawn().object_id, "on", GPU_TYPE)
