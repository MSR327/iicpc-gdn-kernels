#!/usr/bin/env python3
"""Worst-case backbone check from section 4.1: B=64, T=4096, 256 decode steps. Reports peak GPU memory."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

ap = argparse.ArgumentParser()
ap.add_argument("submission")
ap.add_argument("--out", default="/tmp/score.json")
a = ap.parse_args()

sub = load_submission(a.submission)
path = model_path()
model = sub.backbone(load_weights(path), load_dims(path))
report = {"gpu": torch.cuda.get_device_name(0), "cases": []}
g = torch.Generator(device="cuda").manual_seed(0)
with torch.no_grad():
    # Small first, then the largest, then small again, so cached graphs are exercised across shapes.
    for B, T, steps in [(1, 4096, 256), (64, 4096, 256), (64, 1024, 32), (1, 1, 256)]:
        torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
        t0 = time.time()
        logits = model.prefill(ids, T + steps)
        for _ in range(steps):
            logits = model.decode(logits.argmax(-1))
        torch.cuda.synchronize()
        case = dict(B=B, T=T, steps=steps, finite=bool(torch.isfinite(logits).all()),
                    peak_alloc_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                    peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20),
                    seconds=round(time.time() - t0, 1))
        print(case, flush=True)
        report["cases"].append(case)
json.dump(report, open(a.out, "w"), indent=2)
