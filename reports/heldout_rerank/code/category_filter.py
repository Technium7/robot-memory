"""Held-out borrowing with a RAGu-style language category filter: only borrow from tasks whose instruction shares a verb."""
import json, re, sys
from pathlib import Path
src = open(Path(__file__).with_name("rerank_sim_twin2.py")).read().split("g = torch.Generator")[0]
src = src.replace('Path("${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt")',
                  'b/"compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt"')
exec(src)
keys["raw prefix"] = raw_z
keys["original EMA"] = embed(b/"compressor_ema/checkpoints/general_last_h_ema.pt")
TW = {"coffee-push-v3":"coffee-pull-v3","coffee-pull-v3":"coffee-push-v3","assembly-v3":"disassemble-v3","disassemble-v3":"assembly-v3",
      "plate-slide-v3":"plate-slide-back-v3","plate-slide-back-v3":"plate-slide-v3","stick-push-v3":"stick-pull-v3","stick-pull-v3":"stick-push-v3"}
cfg = json.load(open(ROOT/"third_party/lerobot/src/lerobot/envs/metaworld_config.json"))
INSTR = [v for v in cfg.values() if isinstance(v, dict) and isinstance(v.get("coffee-pull-v3"), str)][0]
VERBS = ["pick","place","push","pull","slide","insert","sweep","open","close","rotate","reach","grasp","unplug","get","lock",
         "hammer","dunk","kick","bypass","turn"]
def verbs(t):
    words = re.findall(r"[a-z]+", INSTR[t].lower())
    return [w for w in words if w in VERBS]
V = {t: verbs(t) for t in EVAL_TASKS}
RULES = {"no filter": lambda t, u: True,
         "any shared verb": lambda t, u: bool(set(V[t]) & set(V[u])),
         "main verb": lambda t, u: bool(V[t]) and bool(V[u]) and V[t][0] == V[u][0]}
for t in EVAL_TASKS: print(f"  {t:22s} {V[t]}")
rng = np.random.default_rng(0)
q = np.concatenate([rng.choice(np.flatnonzero(tasks == t), 60, replace=False) for t in EVAL_TASKS])
g = torch.Generator().manual_seed(0)
plan_all = torch.nn.functional.normalize(xyz[q] + 0.6 * torch.randn(len(q), 3, generator=g), dim=-1)  # plan agreement ~0.70
for rule, ok in RULES.items():
    allowed = {t: [u for u in EVAL_TASKS if u != t and ok(t, u)] for t in EVAL_TASKS}
    empty = [t for t in EVAL_TASKS if not allowed[t]]
    twin_kept = sum(TW[t] in allowed[t] for t in TW)
    print(f"\n== {rule}: {len(empty)} tasks with no candidates (no steering); twin still allowed for {twin_kept}/8 twin tasks")
    if rule != "no filter": print("   no candidates:", [t.removesuffix('-v3') for t in empty])
    for name, z in keys.items():
        res = {}
        for k in (1, 5):
            ag, tw, l2 = [], [], []
            for t in EVAL_TASKS:
                if not allowed[t]: continue
                m = tasks[q] == t; qi = q[m]
                others = np.flatnonzero(np.isin(tasks, allowed[t]))
                s = z[qi] @ z[others].T
                cand = torch.as_tensor(others)[s.topk(min(k, len(others)), dim=1).indices]
                score = (plan_all[torch.as_tensor(m)].unsqueeze(1) * xyz[cand]).sum(-1)
                pick = cand[torch.arange(len(qi)), score.argmax(1)]
                ag.append((xyz[qi] * xyz[pick]).sum(-1)); l2.append((act[qi] - act[pick]).norm(dim=-1).mean(-1))
                if t in TW: tw.append(torch.tensor([tasks[i] == TW[t] for i in pick.tolist()]).float())
            a = torch.cat(ag)
            res[k] = f"agree {a.mean():.2f} opp {(a<0).float().mean():.0%} L2 {torch.cat(l2).mean():.2f} twin {torch.cat(tw).mean() if tw else float('nan'):.0%}"
        print(f"   {name:14s} top-1: {res[1]} | rerank5: {res[5]}")
