#!/usr/bin/env python3
"""Exact Section 3.1 & 3.2 NVIDIA L4 scoring-shape benchmark & profiler (keeps starter_kit unmodified)."""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())
import torch

from gdnbench import baseline_slots, load_dims, load_submission, model_path, settings
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _free, check_top1, load_test_set, run_scenario
from gdnbench.kernel_bench import LayerParams, evaluate_kernels, make_inputs, check_case, shape_str
from gdnbench.timing import L2Flush, Spin

SCORING_BENCH_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1048576, 1024],
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
}

SCORING_E2E_SCENARIOS = [
    dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096, points=5),
    dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512, points=5),
    dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096, points=10),
    dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32, points=10),
    dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32, points=10),
]


@torch.no_grad()
def _run_e2e_rounds(backbone, sc, rounds=3):
    """Exact PDF Section 3.2 timing: for decode, prefill untimed, time 32 steps together, median of 3 rounds."""
    g = torch.Generator(device="cuda").manual_seed(42)
    B, T = sc["batch"], sc["prompt"]
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    round_ms = []
    for r in range(rounds):
        prompt = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
        if sc["kind"] == "prefill":
            torch.cuda.synchronize()
            e0.record()
            backbone.prefill(prompt, T)
            e1.record()
            e1.synchronize()
            round_ms.append(e0.elapsed_time(e1))
        else:
            steps = sc["steps"]
            nxt = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
            backbone.prefill(prompt, T + steps)
            torch.cuda.synchronize()
            e0.record()
            for s in range(steps):
                backbone.decode(nxt[:, s])
            e1.record()
            e1.synchronize()
            round_ms.append(e0.elapsed_time(e1))  # total ms for 32 steps (matches Section 3.2)
        _free(backbone)
    return dict(
        rounds_ms=[round(x, 3) for x in round_ms],
        median_ms=round(statistics.median(round_ms), 3),
        per_step_ms=round(statistics.median(round_ms) / sc["steps"], 3) if sc["kind"] == "decode" else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", nargs="?", default="my_submission")
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--e2e-only", action="store_true")
    ap.add_argument("--skip-baseline-e2e", action="store_true")
    ap.add_argument("--out", default="/tmp/score.json")
    a = ap.parse_args()

    t0 = time.time()
    sub = load_submission(a.submission)
    path = model_path()
    dims = load_dims(path)
    weights = __import__("gdnbench.weights", fromlist=["load_weights"]).load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    if not a.kernels_only:
        mine = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
        test_set = load_test_set()
        chk = check_top1(base, mine, test_set, dims.vocab)
        report["e2e_correctness"] = chk
        print(f"[e2e] top1={chk['top1']:.4f} strict={chk['top1_strict']:.4f} "
              f"mismatches={chk['mismatches']}/{chk['positions']} kl_mean={chk['kl_mean']:.2e} pass={chk['passed']}")
        e2e_res = []
        for sc in SCORING_E2E_SCENARIOS:
            # Optional single prefill warmup for prefill scenarios? Measure both raw 3 rounds!
            sub_stats = _run_e2e_rounds(mine, sc, rounds=3)
            if not a.skip_baseline_e2e and sc["name"] != "prefill_b8_t4096":
                base_stats = _run_e2e_rounds(base, sc, rounds=3)
                sp = round(base_stats["median_ms"] / sub_stats["median_ms"], 3)
            else:
                base_stats, sp = None, None
            row = {"scenario": sc["name"], "points": sc["points"], "submission": sub_stats, "baseline": base_stats, "speedup": sp}
            e2e_res.append(row)
            print(f"[e2e] {sc['name']:<20} ({sc['points']:>2} pts) sub_med={sub_stats['median_ms']:8.3f} ms "
                  f"rounds={sub_stats['rounds_ms']} sp={sp}")
        report["e2e_scoring"] = e2e_res
        del mine

    if not a.e2e_only:
        params = LayerParams(base.model)
        # Monkeypatch BENCH_SHAPES in memory only (never modifies starter_kit on disk)
        import gdnbench.kernel_bench as kb
        kb.BENCH_SHAPES = SCORING_BENCH_SHAPES
        settings.BENCH_SHAPES = SCORING_BENCH_SHAPES
        # Keep only tiny CHECK_SHAPES so all scoring shapes run cleanly
        del base, weights
        torch.cuda.empty_cache()
        report["kernels_scoring"] = evaluate_kernels(sub.slots, sub.provided, params, {}, quick=False)
    else:
        del base, weights
        torch.cuda.empty_cache()

    report["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(a.out, "w"), indent=2, default=str)
    print(f"done in {report['wall_seconds']} s -> {a.out}")


if __name__ == "__main__":
    main()
