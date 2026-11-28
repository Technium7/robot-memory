"""Offline RAGu-style warp check. For held-out query windows, take the memory the gated twin v2 + rerank arm would steer with
(cosine >= 0.955, plan agreement >= 0.4) and compare its real hand path with the query's real future path:
  unwarped: memory displacements started from the query's hand position (what steering transplants today)
  warp obj: memory path moved by the object offset (obj_query - obj_memory), blended in from the query hand over 25 steps
  warp obj->target: as above, but after the memory closes its gripper the offset switches to the target/goal offset
Also the same with the task's own memories (other episodes of the same task) for reference."""
import numpy as np, torch
from pathlib import Path
src = open(Path(__file__).with_name("rerank_sim_twin2.py")).read().split("g = torch.Generator")[0].replace(
 'Path("${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt")',
 'b/"compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt"')
exec(src)
z = keys["twin v2"]; ts = np.array(comp["timestep"]).astype(int)
HP = np.load(Path(__file__).with_name("hand_paths.npy"), allow_pickle=True).item()
F = lambda v: torch.nn.functional.normalize(v, dim=-1)
def seg(eid, k, n=51):
    h = HP[eid]["hand"]; s = h[k:k + n]
    return np.concatenate([s, np.repeat(s[-1:], n - len(s), 0)]) if len(s) < n else s
def grip_closed(eid, k, n=51):
    g = HP[eid]["grip"]; s = g[k:k + n]
    s = np.concatenate([s, np.repeat(s[-1:], n - len(s))]) if len(s) < n else s
    return np.maximum.accumulate(s > 0)  # closed from the first close command on
J = 25; ramp = np.clip(1 - np.arange(51) / J, 0, 1)[:, None]
def paths(qe, qk, me, mk):
    T = seg(qe, qk); M = seg(me, mk); p = T[0]
    U = p + (M - M[0])
    d_obj = HP[qe]["obj"] - HP[me]["obj"]; d_tgt = HP[qe]["target"] - HP[me]["target"]
    W1 = M + d_obj; W1 = W1 + ramp * (p - W1[0])
    closed = grip_closed(me, mk)[:, None]
    W2 = M + np.where(closed, d_tgt, d_obj); W2 = W2 + ramp * (p - W2[0])
    return T, {"unwarped": U, "warp obj": W1, "warp obj->target": W2}
def metrics(T, P):
    e = np.linalg.norm(P - T, axis=1)
    dT, dP = T[25] - T[0], P[25] - P[0]
    cos = float(dT @ dP / (np.linalg.norm(dT) * np.linalg.norm(dP) + 1e-9))
    return e[1:26].mean() * 100, e[1:51].mean() * 100, cos
rng = np.random.default_rng(0); g = torch.Generator().manual_seed(0)
FOCUS = {"assembly-v3", "hammer-v3", "push-v3"}
for setting in ("held-out (other tasks)", "own task (other episodes)"):
    acc = {}  # (group, method) -> list of (e25, e50, cos)
    npass = 0; ntot = 0
    for t in EVAL_TASKS:
        qi = rng.choice(np.flatnonzero(tasks == t), 60, replace=False)
        if setting.startswith("held"):
            others = np.flatnonzero(tasks != t)
        else:
            others = np.flatnonzero(tasks == t)
        s = z[qi] @ z[others].T
        if not setting.startswith("held"):
            s[torch.as_tensor(ep[qi][:, None] == ep[others][None, :])] = -9
        v, i = s.topk(5, dim=1); cand = torch.as_tensor(others)[i]
        plan = F(xyz[qi] + 0.6 * torch.randn(len(qi), 3, generator=g))
        sc = (plan.unsqueeze(1) * xyz[cand]).sum(-1); r = sc.argmax(1); ar = torch.arange(len(qi))
        pick = cand[ar, r].numpy(); cos = v[ar, r]; pa = sc[ar, r]
        ok = ((pa >= 0.4) & (cos >= 0.955)).numpy() if setting.startswith("held") else np.ones(len(qi), bool)
        ntot += len(qi); npass += ok.sum()
        for n, (q, m) in enumerate(zip(qi, pick)):
            if not ok[n]: continue
            T, P = paths(ep[q], ts[q], ep[m], ts[m])
            phase = "approach (t<50)" if ts[q] < 50 else "later (t>=50)"
            for meth, X in P.items():
                for grp in ("all", phase) + (("assembly/hammer/push",) if t in FOCUS else ()):
                    acc.setdefault((grp, meth), []).append(metrics(T, X))
    print(f"\n=== {setting}: {npass}/{ntot} query windows used" + (" (pass the gate)" if setting.startswith("held") else ""))
    print(f"   {'group':22s} {'method':18s} err1-25cm err1-50cm  25-step dir cos   n")
    for grp in ("all", "approach (t<50)", "later (t>=50)", "assembly/hammer/push"):
        for meth in ("unwarped", "warp obj", "warp obj->target"):
            a = np.array(acc.get((grp, meth), [[np.nan] * 3]))
            print(f"   {grp:22s} {meth:18s} {a[:,0].mean():8.1f} {a[:,1].mean():9.1f}   {a[:,2].mean():+.2f}  {len(a)}")
