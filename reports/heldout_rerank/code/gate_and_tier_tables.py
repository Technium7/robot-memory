"""Recompute the gated-arm, no-early-steering and difficulty-tier tables in reports/heldout_rerank/README.md."""
import glob, json, os, sys
from pathlib import Path
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from robot_memory.task_roster import EVAL_TASKS, tier_of
B = ROOT / "results/general_task_benchmark"; H = B / "heldout_borrowing"; G = B / "ema_conditions_raw/borrow_gate"
def load(d):
    out = {}
    for f in glob.glob(str(d) + "/*.jsonl"):
        t = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); r["_t"] = t; out[r["episode_id"]] = r
    return out
def cmp(A, Bs, keep=lambda t: True, ids=None):
    I = [e for e in A if e in Bs and keep(A[e]["_t"]) and (ids is None or e in ids)]
    x = sum(A[e]["success"] and not Bs[e]["success"] for e in I); y = sum(Bs[e]["success"] and not A[e]["success"] for e in I)
    return f"{sum(A[e]['success'] for e in I)/len(I):.3f} vs {sum(Bs[e]['success'] for e in I)/len(I):.3f}  {x}/{y}  p={binomtest(x, x+y).pvalue if x+y else 1:.2g}  n={len(I)}"
b50 = {}
for t in EVAL_TASKS:
    for l in open(B / f"online/{t}/base.jsonl"):
        r = json.loads(l); r["_t"] = t; b50[r["episode_id"]] = r
b25 = load(G / "raw_rb_cap4_gate1.01_replan25")
ids30 = set(load(H / "cross_task/exclude"))
GATED = {"gated r/b": "comp-cross_task_twin_rb_cap4_gate0.4_replan25_cut0.955_rerank5",
         "gated b-only": "comp-cross_task_twin_rb_cap4_gate0.4_replan25_cut0.955_r0.3266_rerank5",
         "gated, no early steering": "comp-cross_task_twin_rb_cap4_gate0.4_replan25_cut0.955_skip2_rerank5"}
print("== replan 25, vs no steering replan 25 (all 35 tasks)")
for k, v in GATED.items(): print(f"  {k:26s} {cmp(load(G / v), b25, ids=ids30)}")
R50 = {"raw prefix r/b": B / "ema_conditions_raw/exclude_task_m50", "raw prefix cosine-only": B / "ema_conditions_raw/exclude_task_m50_cosine_raw",
       "original EMA": B / "ema_conditions/exclude_task_m50", "cross-task top-1": H / "cross_task/exclude", "cross-task + rerank": H / "cross_task_rerank5/exclude",
       "cross-task + rerank free": H / "cross_task_rerank5_free/exclude", "cross-task + rerank b-only": H / "cross_task_rerank5_bonly/exclude",
       "twin v1 + rerank": H / "cross_twin_rerank5/exclude", "twin v2 top-1": H / "cross_twin2/exclude", "twin v2 + rerank": H / "cross_twin2_rerank5/exclude"}
tier = {t: tier_of(t) for t in EVAL_TASKS}
for name, keep in (("very hard", lambda t: tier[t] == "very_hard"), ("hard", lambda t: tier[t] == "hard"),
                   ("hard + very hard", lambda t: tier[t] in ("hard", "very_hard")), ("medium", lambda t: tier[t] == "medium")):
    print(f"== tier {name} (first 30 episodes per task)")
    for k, d in R50.items(): print(f"  {k:26s} {cmp(load(d), b50, keep, ids30)}")
    for k, v in GATED.items(): print(f"  {k:26s} {cmp(load(G / v), b25, keep, ids30)}")
