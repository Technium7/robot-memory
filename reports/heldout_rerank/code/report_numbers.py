"""Recompute every number in reports/heldout_rerank/README.md from the per-episode results."""
import json, glob, os
from math import comb
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[3] / "results" / "general_task_benchmark")
H = "heldout_borrowing"
def load(path):
    out = {}
    for f in glob.glob(path):
        t = os.path.basename(os.path.dirname(f)) if f.endswith("/base.jsonl") else os.path.basename(f)[:-6]
        for r in map(json.loads, open(f)): r["_task"] = t; out[(t, r["episode_id"])] = r
    return out
runs = {"old_ema": load("ema_conditions/exclude_task_m50/*.jsonl"), "cross_task": load(f"{H}/cross_task/exclude/*.jsonl"),
        "rerank5": load(f"{H}/cross_task_rerank5/exclude/*.jsonl"), "free": load(f"{H}/cross_task_rerank5_free/exclude/*.jsonl"),
        "bonly": load(f"{H}/cross_task_rerank5_bonly/exclude/*.jsonl"), "twin1": load(f"{H}/cross_twin_rerank5/exclude/*.jsonl"), "twin2": load(f"{H}/cross_twin2_rerank5/exclude/*.jsonl")}
ids = sorted(runs["cross_task"])
runs["base"] = load("online/*/base.jsonl")
def ok(n, i): return bool(runs[n][i]["success"])
def rate(n): return sum(ok(n, i) for i in ids) / len(ids)
def mc(a, b):
    x = sum(ok(a, i) and not ok(b, i) for i in ids); y = sum(ok(b, i) and not ok(a, i) for i in ids); m = x + y
    return x, y, min(1, 2 * sum(comb(m, k) for k in range(min(x, y) + 1)) / 2**m)
print("paired episodes", len(ids))
for n in runs: print(f"{n:10s} missing {sum(i not in runs[n] for i in ids)}", f"rate {rate(n):.3f}" if all(i in runs[n] for i in ids) else "")
for a, b in [("cross_task","old_ema"),("rerank5","cross_task"),("free","rerank5"),("bonly","rerank5"),("twin1","rerank5"),("twin2","rerank5"),("twin2","twin1"),("twin2","cross_task"),("twin2","base"),("rerank5","base"),("cross_task","base"),("old_ema","base")]:
    x, y, p = mc(a, b); print(f"{a} vs {b}: only-A {x} only-B {y} p={p:.2g}")
for n in ["rerank5","free","twin1","twin2","bonly"]:
    sw = ag = t1 = op = t1op = c = 0
    for i in ids:
        for ch in runs[n][i].get("rerank") or []:
            c += 1; sw += ch.get("rerank_rank", 0) != 0; ag += ch["plan_agreement"]; t1 += ch["top1_plan_agreement"]
            op += ch["plan_agreement"] < 0; t1op += ch["top1_plan_agreement"] < 0
    print(f"{n}: chunks {c} swapped {sw/c:.2f} agree {ag/c:.2f} (top1 {t1/c:.2f}) opposite {op/c:.2f} (top1 {t1op/c:.2f})")
# per-task rerank vs top-1
from collections import defaultdict
t = defaultdict(lambda: [0, 0, 0, 0])
for i in ids:
    k = i[0]; t[k][0] += ok("rerank5", i); t[k][1] += ok("cross_task", i); t[k][2] += ok("base", i); t[k][3] += 1
d = sorted(((a - b), k, a, b, bs) for k, (a, b, bs, n) in t.items())
print("rerank hurt:", [(k, a, b) for _, k, a, b, bs in d[:5]]); print("rerank helped:", [(k, a, b) for _, k, a, b, bs in d[-6:]])
print("tasks where rerank >= base:", sum(a >= bs for _, k, a, b, bs in d), "of", len(d))
