#!/usr/bin/env python3
"""Backbone correctness on batches larger than the development set (which stops at B=32, T=512).

Uses the organisers' check_top1 and make_test_set on their eval_tokens.json text."""
import argparse, json, os, sys
sys.path.insert(0, os.getcwd())
import torch
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import DATA, _compare, _free, check_top1, load_test_set, make_test_set
from gdnbench.weights import load_weights

# (B, T, D): each row hits a different code path (B<=4, B<=32, B>32, chunked prefill when B*T > 32768)
CONFIGS = [(1, 4096, 32), (4, 4096, 32), (8, 4096, 32), (16, 1024, 32), (33, 1000, 16), (64, 1024, 32), (64, 4096, 8)]



@torch.no_grad()
def check_sliced_base(base, mine, prompt, cont, vocab, step=8):
    """Same test, but the reference model runs `step` rows at a time: at B=64, T=4096 it does not fit beside ours.
    The submission still sees the whole batch."""
    T, D = prompt.shape[1], cont.shape[1]
    ours = [mine.prefill(prompt, T + D).clone()] + [mine.decode(cont[:, j]).clone() for j in range(D - 1)]
    ours = [x.cpu() for x in ours]
    mine.conv_cache, mine.ssm_cache, mine.k_cache, mine.v_cache = {}, {}, {}, {}
    mine._graphs.clear(); mine._graph_bytes = 0
    torch.cuda.empty_cache()
    agree, kls, finite = [], [], True
    for b0 in range(0, prompt.shape[0], step):
        lb = base.prefill(prompt[b0:b0 + step], T + D)
        for j in range(D):
            a_, _, k, f = _compare(lb, ours[j][b0:b0 + step].cuda(), vocab)
            agree.append(a_.float().cpu()); kls.append(k.cpu()); finite &= f
            if j < D - 1:
                lb = base.decode(cont[b0:b0 + step, j])
        _free(base)
    agree, kls = torch.cat(agree), torch.cat(kls)
    res = dict(top1=agree.mean().item(), positions=int(agree.numel()), mismatches=int((agree == 0).sum().item()),
               kl_mean=kls.mean().item(), kl_max=kls.max().item(), finite=finite, base_in_slices=step)
    res["passed"] = bool(finite and res["top1"] >= 0.98 and res["kl_mean"] <= 1e-2)
    return res


ap = argparse.ArgumentParser()
ap.add_argument("submission")
ap.add_argument("--out", default="/tmp/score.json")
a = ap.parse_args()

sub = load_submission(a.submission)
path = model_path()
dims = load_dims(path)
weights = load_weights(path)
base = SlotBackbone(weights, dims, baseline_slots())
mine = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
tokens = json.load(open(os.path.join(DATA, "eval_tokens.json")))["token_ids"]
# the text is shorter than the longest window, so repeat it until the windows fit
while len(tokens) < 3 * max(t + d for _, t, d in CONFIGS):
    tokens = tokens + tokens
data = make_test_set([tokens], CONFIGS)
json.dump(data, open("/tmp/large_set.json", "w"))

report = {"gpu": torch.cuda.get_device_name(0), "cases": []}
for (B, T, D), batch in zip(CONFIGS, load_test_set("/tmp/large_set.json")):
    try:
        r = (check_sliced_base(base, mine, *batch, dims.vocab) if B * T > 100_000
             else check_top1(base, mine, [batch], dims.vocab))
    except Exception as e:  # keep going: an OOM in one shape should not hide the others
        r = {"error": repr(e)[:400], "passed": False}
        torch.cuda.empty_cache()
    report["cases"].append({"B": B, "T": T, "D": D, **r})
    print(B, T, D, r, flush=True)
    json.dump(report, open(a.out, "w"), indent=2)
