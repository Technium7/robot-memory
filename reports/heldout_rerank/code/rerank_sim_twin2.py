"""(1) Own-task retrieval quality per key. (2) Held-out borrowing with top-k rerank by agreement with a 'plan'
(the query's true 25-step motion, optionally noised to mimic an imperfect VLA plan)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np, torch
from robot_memory.compressors import compressor_input
from robot_memory.embedding_geometry import apply_mean_center
from robot_memory.paths import results_dir
from robot_memory.task_roster import EVAL_TASKS
from eval_ema_conditions import _load_shared
from eval_ema_conditions_raw import _raw_bank
from eval_kv_steering import _load_encoder
TWINS = {"coffee-push-v3":"coffee-pull-v3","coffee-pull-v3":"coffee-push-v3","assembly-v3":"disassemble-v3","disassemble-v3":"assembly-v3",
         "plate-slide-v3":"plate-slide-back-v3","plate-slide-back-v3":"plate-slide-v3","push-v3":"push-back-v3","push-back-v3":"push-v3"}
b = results_dir() / "general_task_benchmark"
comp = _load_shared(b / "compressor_ema" / "banks" / "shared_m50.npz", 50); raw = _raw_bank(b, comp)
tasks = np.array([str(t) for t in comp["task_id"]]); ep = np.array([str(e) for e in comp["episode_id"]])
act = torch.as_tensor(comp["action_chunk"]).float()
xyz = torch.nn.functional.normalize(act[:, :25, :3].sum(1), dim=-1)
raw_z = torch.nn.functional.normalize(raw["z"].float(), dim=-1)
def embed(p):
    m = _load_encoder(p.parents[1], "last_h", "cpu", checkpoint_path=p)
    with torch.no_grad(): z = torch.nn.functional.normalize(m(compressor_input(raw_z.unsqueeze(1), "last_h")).float(), dim=-1)
    return apply_mean_center(z, m.center_mean.float()) if getattr(m, "center_mean", None) is not None else z
keys = {"twin v2": embed(b/"compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt"),
        "EMA cross-task": embed(b/"compressor_ema_cross_task/checkpoints/general_last_h_ema_cross_task.pt")}
g = torch.Generator().manual_seed(0)
rng = np.random.default_rng(0)
q = np.concatenate([rng.choice(np.flatnonzero(tasks == t), 60, replace=False) for t in EVAL_TASKS])
def noisy_plan(sigma):
    p = xyz[q] + sigma * torch.randn(len(q), 3, generator=g)
    return torch.nn.functional.normalize(p, dim=-1)
print("(1) OWN-TASK retrieval (top-1 from other episodes of the same task)")
for name, z in keys.items():
    agree = []; l2 = []
    for t in EVAL_TASKS:
        qi = q[tasks[q] == t]; ref = np.flatnonzero(tasks == t)
        s = z[qi] @ z[ref].T
        s[torch.as_tensor(ep[qi][:, None] == ep[ref][None, :])] = -9
        pick = ref[s.argmax(1).numpy()]
        agree.append((xyz[qi] * xyz[pick]).sum(-1)); l2.append((act[qi] - act[pick]).norm(dim=-1).mean(-1))
    a = torch.cat(agree); print(f"  {name:15s} direction agreement {a.mean():.2f}  opposite {(a<0).float().mean():.0%}  L2 {torch.cat(l2).mean():.2f}")
print("\n(2) HELD-OUT borrowing, all 35 tasks: top-k by key, then pick best agreement with the plan")
for sigma, label in ((0.0, "oracle plan"), (0.6, "noisy plan"), (1.2, "very noisy plan")):
    plan = noisy_plan(sigma); pq = float((plan * xyz[q]).sum(-1).mean())
    print(f"  plan = {label} (plan vs true motion agreement {pq:.2f})")
    for name, z in keys.items():
        row = []
        for k in (1, 5, 20):
            ag = []; tw = []
            for t in EVAL_TASKS:
                m = tasks[q] == t; qi = q[m]; others = np.flatnonzero(tasks != t)
                s = z[qi] @ z[others].T
                top = s.topk(k, dim=1).indices
                cand = torch.as_tensor(others)[top]
                score = (plan[torch.as_tensor(m)].unsqueeze(1) * xyz[cand]).sum(-1)
                pick = cand[torch.arange(len(qi)), score.argmax(1)]
                ag.append((xyz[qi] * xyz[pick]).sum(-1))
                if t in TWINS: tw.append(torch.tensor([tasks[i] == TWINS[t] for i in pick.tolist()]).float())
            a = torch.cat(ag); row.append(f"k={k:<2d} agree {a.mean():.2f} opp {(a<0).float().mean():.0%} twin {torch.cat(tw).mean():.0%}")
        print(f"    {name:15s} " + " | ".join(row))
