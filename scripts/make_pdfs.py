#!/usr/bin/env python3
"""Rebuild the write-up tables from result JSONs and compile the one-page PDFs.

Usage: python3 scripts/make_pdfs.py [--l4 SCORE.json]
"""
import argparse, json, math, pathlib, shutil, subprocess, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX = ROOT / "docs/tex"
KERNELS = ["conv1d_prefill", "conv1d_decode", "gated_rmsnorm", "gdn_decode", "gdn_prefill"]


def load(p):
    return json.loads((ROOT / p).read_text())


def geo(v):
    return math.prod(v) ** (1 / len(v))


def table(head, rows):
    cols = "l" + "r" * (len(head) - 1)
    body = "\n".join(" & ".join(r) + r" \\" for r in [head] + rows[:1]).split("\n")
    lines = [r"\begin{center}\small", r"\begin{tabular}{%s}" % cols, r"\toprule", body[0], r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{center}"]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l4", help="score json measured on an L4 (adds L4 columns)")
    args = ap.parse_args()
    gpus = [("T4", "results/t4_v7/score_v7.json"), ("L40S", "results/l40s/score_v7_l40s_scoring.json")]
    if args.l4:
        gpus.insert(0, ("L4", args.l4))
    runs = [(n, load(p)) for n, p in gpus]
    out = TEX / "tables"
    for k in KERNELS:
        head = ["Scoring shape"] + [f"{n} {c}" for n, _ in runs for c in ("base ms", "ours ms", "speedup")]
        rows = []
        for i, t in enumerate(runs[0][1]["kernels_scoring"][k]["timing"]):
            row = [t["shape"].replace("x", r"$\times$")]
            for _, d in runs:
                u = d["kernels_scoring"][k]["timing"][i]
                assert u["shape"] == t["shape"]
                row += [f"{u['baseline_ms']:.3f}", f"{u['submission_ms']:.3f}", f"{u['speedup']:.2f}$\\times$"]
            rows.append(row)
        rows.append(["geomean"] + sum(([ "", "", f"{geo([x['speedup'] for x in d['kernels_scoring'][k]['timing']]):.2f}$\\times$"] for _, d in runs), []))
        (out / f"{k}.tex").write_text(table(head, rows))

    # Backbone: evaluate.py scenarios (the only run with a baseline on every GPU)
    ev = [("T4", load("results/t4_v7/eval_v7.json")), ("L40S", load("results/l40s/recheck_eval_l40s.json"))]
    head = [r"\texttt{evaluate.py} scenario"] + [f"{n} {c}" for n, _ in ev for c in ("base ms", "ours ms", "speedup")]
    rows = []
    for i, t in enumerate(ev[0][1]["e2e"]["timing"]):
        row = [r"\texttt{%s}" % t["scenario"].replace("_", r"\_")]
        for _, d in ev:
            u = d["e2e"]["timing"][i]
            row += [f"{u['baseline_ms']:.1f}", f"{u['submission_ms']:.2f}", f"{u['speedup']:.2f}$\\times$"]
        rows.append(row)
    rows.append(["geomean"] + sum((["", "", f"{d['e2e']['speedup']:.2f}$\\times$"] for _, d in ev), []))
    (out / "backbone.tex").write_text(table(head, rows))

    with tempfile.TemporaryDirectory() as tmp:
        for name in KERNELS + ["backbone"]:
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                f"-output-directory={tmp}", f"{name}.tex"], cwd=TEX, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{name}: {r.stdout[-2000:]}")
            pages = r.stdout.split("Output written on")[1].split("(")[1].split(",")[0]
            print(name, pages)
            assert pages == "1 page", f"{name} is {pages}"
            shutil.copy(f"{tmp}/{name}.pdf", ROOT / f"my_submission/docs/{name}.pdf")


if __name__ == "__main__":
    main()
