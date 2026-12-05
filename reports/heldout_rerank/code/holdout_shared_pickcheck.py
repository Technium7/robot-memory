# runs on top of origin/main (006d215), from the repo root; load_key comes from scripts/eval_libero_steering.py, which is not committed
"""Offline: with Jack's held-out EMA key and a shared 35-task bank (own task included), how often is the top match the query's own task?
Queries are expert retrieval_test windows of the 10 held-out tasks (never in the bank). No rollouts."""
import collections, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts")
from eval_libero_steering import load_key
from robot_memory.features import load_episode_arrays
from robot_memory.memory_bank import compressor_input, embed_rows

HELD = "dial-turn disassemble drawer-open hammer handle-pull plate-slide-back plate-slide push-wall reach sweep-into".split()
ckpt = Path("results/general_task_benchmark/ema_compressor_holdout10/compressor/checkpoints/general_last_h_ema.pt")
meta = torch.load(ckpt, map_location="cpu", weights_only=False)
for k, v in meta.items():
    if "task" in k and isinstance(v, (list, tuple)):
        print(k, len(v), "held-out tasks present:", [t for t in HELD if t + "-v3" in v])
module, center = load_key(ckpt, "cuda")
ref = np.load("results/general_task_benchmark/banks/shared_m50.npz")
bank_task, bank_ep, bank_t = ref["task_id"].astype(str), ref["episode_id"].astype(str), ref["timestep"]

def data_dir(task):
    d = Path("data/tasks") / task
    return d if (d / "manifest.json").exists() else Path("data/kv_push_wall")

rows = collections.defaultdict(list)
for i, e in enumerate(bank_ep):
    rows[e].append(i)
key_z, raw_z = [None] * len(bank_ep), [None] * len(bank_ep)
for e, idx in rows.items():
    ep = load_episode_arrays(data_dir(bank_task[idx[0]]), e, "features_last_h")
    f = ep["features"][[ep["timesteps"].index(int(bank_t[i])) for i in idx]]
    k, r = embed_rows(module, "last_h", f, "cuda"), compressor_input(f, "last_h").reshape(len(idx), -1)
    for j, i in enumerate(idx):
        key_z[i], raw_z[i] = k[j], r[j]
norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
mean = center.float().reshape(-1)
embed = {"heldout_ema_key": lambda x: norm(norm(x) - mean), "raw_last_h": norm}
banks = {"heldout_ema_key": embed["heldout_ema_key"](torch.stack(key_z)).cuda(), "raw_last_h": norm(torch.stack(raw_z)).cuda()}
tasks = np.array(bank_task)
print("bank windows", len(bank_ep), "episodes", len(rows), "tasks", len(set(bank_task)), "raw dim", banks["raw_last_h"].shape[1])
out = {}
for short in HELD:
    task = short + "-v3"
    manifest = json.loads((data_dir(task) / "manifest.json").read_text())
    q_ids = manifest["roles"]["retrieval_test"]
    assert not set(q_ids) & set(bank_ep)
    eps = [load_episode_arrays(data_dir(task), e, "features_last_h") for e in q_ids]
    f = torch.cat([e["features"] for e in eps])
    t = np.array([s for e in eps for s in e["timesteps"]])
    q = {"heldout_ema_key": embed["heldout_ema_key"](embed_rows(module, "last_h", f, "cuda")),
         "raw_last_h": norm(compressor_input(f, "last_h").reshape(len(f), -1))}
    own_mask = torch.from_numpy(tasks == task).cuda()
    out[task] = {}
    for name in q:
        sim = q[name].cuda() @ banks[name].T
        top = sim.topk(3, dim=1).indices.cpu().numpy()
        is_own = tasks[top] == task
        wrong = collections.Counter(tasks[top[:, 0]][~is_own[:, 0]])
        out[task][name] = {"windows": len(t), "top1_own": float(is_own[:, 0].mean()), "top3_own": float(is_own.mean()),
                           "top1_own_first50": float(is_own[t < 50, 0].mean()), "top1_own_later": float(is_own[t >= 50, 0].mean()) if (t >= 50).any() else None,
                           "main_wrong": [(k, round(v / len(t), 2)) for k, v in wrong.most_common(2)]}
for name in banks:
    print(f"== {name}")
    for task, r in out.items():
        x = r[name]
        later = "-" if x["top1_own_later"] is None else f"{x['top1_own_later']:.0%}"
        print(f"{task:22s} n={x['windows']:4d} top1 {x['top1_own']:.0%} top3 {x['top3_own']:.0%} first50 {x['top1_own_first50']:.0%} later {later} wrong {x['main_wrong']}")
    print("MACRO top1", f"{np.mean([r[name]['top1_own'] for r in out.values()]):.1%}", "top3", f"{np.mean([r[name]['top3_own'] for r in out.values()]):.1%}")
Path("reports/heldout_rerank/data/holdout_shared_pickcheck.json").write_text(json.dumps(out, indent=1))
