"""Among held-out picks that PASS the gate (agreement with plan >= 0.4, cosine >= 0.955), how do the memory chunks differ from
the task's true chunk: xyz direction (25 steps), speed ratio, gripper mismatch, and divergence later in the 50-step chunk."""
exec(open(__import__("pathlib").Path(__file__).with_name("rerank_sim_twin2.py")).read().split("g = torch.Generator")[0].replace(
 'Path("${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt")',
 'b/"compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt"'))
z = keys["twin v2"]
print("action dims", act.shape)
rng = np.random.default_rng(0); g = torch.Generator().manual_seed(0)
F = lambda v: torch.nn.functional.normalize(v, dim=-1)
rows = []
for t in EVAL_TASKS:
    qi = np.flatnonzero(tasks == t); qi = rng.choice(qi, min(200, len(qi)), replace=False)
    others = np.flatnonzero(tasks != t)
    s = z[qi] @ z[others].T; v, i = s.topk(5, dim=1); cand = torch.as_tensor(others)[i]
    plan = F(xyz[qi] + 0.6 * torch.randn(len(qi), 3, generator=g))
    sc = (plan.unsqueeze(1) * xyz[cand]).sum(-1); r = sc.argmax(1); ar = torch.arange(len(qi))
    pick = cand[ar, r]; cos = v[ar, r]; pa = sc[ar, r]
    m = (pa >= 0.4) & (cos >= 0.955)
    if m.sum() == 0: rows.append((t, 0)); continue
    Q, P = act[qi][m], act[pick][m]
    d25 = (F(Q[:, :25, :3].sum(1)) * F(P[:, :25, :3].sum(1))).sum(-1)
    d50 = (F(Q[:, 25:50, :3].sum(1)) * F(P[:, 25:50, :3].sum(1))).sum(-1)
    speed = (P[:, :25, :3].norm(dim=-1).mean(1) / Q[:, :25, :3].norm(dim=-1).mean(1).clamp_min(1e-3))
    grip = ((Q[:, :25, 3] > 0) != (P[:, :25, 3] > 0)).float().mean(1)
    rows.append((t, float(m.float().mean()), float(d25.mean()), float(d50.mean()), float(speed.median()), float(grip.mean())))
print(f"{'task':22s} pass  true-dir(1-25) true-dir(26-50) speed  grip-mismatch")
for r in sorted(rows, key=lambda r: r[0] not in ("assembly-v3","hammer-v3","push-v3","push-back-v3")):
    if len(r) == 2: print(f"{r[0]:22s} {r[1]:.0%}"); continue
    print(f"{r[0]:22s} {r[1]:4.0%}  {r[2]:+.2f}          {r[3]:+.2f}           {r[4]:.2f}   {r[5]:.0%}")
