"""Full bank (own task included, same episode removed): top-1 vs top-k rerank by agreement with a noisy plan."""
exec(open(__import__("pathlib").Path(__file__).with_name("rerank_sim_twin2.py")).read().split('g = torch.Generator')[0].replace(
 'keys = {', 'keys = {"original EMA": embed(b/"compressor_ema/checkpoints/general_last_h_ema.pt"), '))
g = torch.Generator().manual_seed(0); rng = np.random.default_rng(0)
q = np.concatenate([rng.choice(np.flatnonzero(tasks == t), 60, replace=False) for t in EVAL_TASKS])
for sigma, label in ((0.0, "oracle"), (0.6, "noisy"), (1.2, "very noisy")):
    plan = torch.nn.functional.normalize(xyz[q] + sigma * torch.randn(len(q), 3, generator=g), dim=-1)
    print(f"plan={label} (plan agreement {float((plan*xyz[q]).sum(-1).mean()):.2f})")
    for name, z in keys.items():
        row = []
        for k in (1, 5):
            s = z[q] @ z.T
            s[torch.as_tensor(ep[q][:, None] == ep[None, :])] = -9
            cand = s.topk(k, dim=1).indices
            pick = cand[torch.arange(len(q)), (plan.unsqueeze(1) * xyz[cand]).sum(-1).argmax(1)]
            a = (xyz[q] * xyz[pick]).sum(-1); own = (tasks[pick.numpy()] == tasks[q]).mean()
            l2 = (act[q] - act[pick]).norm(dim=-1).mean(-1).mean()
            row.append(f"k={k} agree {a.mean():.2f} opp {(a<0).float().mean():.0%} own-task {own:.0%} L2 {l2:.2f}")
        print(f"  {name:15s} " + " | ".join(row))
