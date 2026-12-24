#!/usr/bin/env python3
"""Assemble the job folder for modal_job.py: handout, submissions (current, older, variants) and plan.json.

    python3 scripts/build_job.py <out_dir> --old <folder of the previous submission>
    modal volume put -f qwen35-weights <out_dir>/ job/
"""
import argparse
import json
import pathlib
import shutil

REPO = pathlib.Path(__file__).resolve().parent.parent
SPLITS = "n_splits = 32 if B <= 4 else 8"

# name -> [(file, old, new, expected number of matches)]
VARIANTS = {
    "w8_b64": [("backbone_opt.py", "use_w8_wide = B <= 32", "use_w8_wide = B <= 64", 1)],
    "w8_off": [("backbone_opt.py", "use_w8 = B <= 4", "use_w8 = False", 1),
               ("backbone_opt.py", "use_w8_wide = B <= 32", "use_w8_wide = False", 1)],
    "splits_b64_16": [("backbone_opt.py", SPLITS, "n_splits = 32 if B <= 4 else 16", 1)],
    "splits_b64_32": [("backbone_opt.py", SPLITS, "n_splits = 32", 1)],
    "splits_b1_16": [("backbone_opt.py", SPLITS, "n_splits = 16 if B <= 4 else 8", 1)],
    "splits_b1_64": [("backbone_opt.py", SPLITS, "n_splits = 64 if B <= 4 else 8", 1)],
    "dec_vec4_always": [("kernels.cu", "if (B >= 16) {", "if (B >= 1) {", 2)],
    "dec_vec4_never": [("kernels.cu", "if (B >= 16) {", "if (B >= 1000000) {", 2)],
    "fwd_v32_never": [("kernels.cu", "if (BH <= 32) {", "if (BH <= 0) {", 1)],
    "fwd_v32_upto128": [("kernels.cu", "if (BH <= 32) {", "if (BH <= 128) {", 1)],
    "prefill_chunk_64k": [("backbone_opt.py", "32768", "65536", 2)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--old", help="folder of the previous submission, for comparison")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    ignore = shutil.ignore_patterns("__pycache__", ".build", "score*.json")
    handout = out / "handout"
    shutil.copytree(REPO / "starter_kit" / "gdn_kernel_challenge", handout, ignore=ignore)
    shutil.copytree(REPO / "scripts", out / "scripts", ignore=ignore)
    shutil.copytree(REPO / "my_submission", handout / "v7", ignore=ignore)
    if a.old:
        shutil.copytree(a.old, handout / "v6", ignore=ignore)
    for name, edits in VARIANTS.items():
        dst = handout / name
        shutil.copytree(REPO / "my_submission", dst, ignore=ignore)
        for file, old, new, count in edits:
            text = (dst / file).read_text()
            assert text.count(old) == count, f"{name}: {old!r} matches {text.count(old)} times, expected {count}"
            (dst / file).write_text(text.replace(old, new))

    scripts = "../scripts"
    bench = [f"{scripts}/l4_score_bench.py"]

    def score(step, sub):
        return {"name": step, "cmd": bench + [sub, "--skip-baseline-e2e"]}

    # Ordered by value: whatever finishes first matters most.
    plan = [score("score_v7", "v7"),
            {"name": "eval_v7", "cmd": ["evaluate.py", "v7"]},
            {"name": "stress_v7", "cmd": [f"{scripts}/stress.py", "v7"]}]
    if a.old:
        plan.append(score("score_v6", "v6"))
    plan.append({"name": "profile_v7", "cmd": [f"{scripts}/profile_sm89.py", "v7"]})
    plan += [score(f"score_{n}", n) for n in VARIANTS]
    plan.append(score("score_v7_repeat", "v7"))  # run-to-run noise
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(len(plan), "steps")


if __name__ == "__main__":
    main()
