exec(open(__import__("pathlib").Path(__file__).with_name("rerank_sim_twin2.py")).read().split('g = torch.Generator')[0])
rng = np.random.default_rng(0)
q = np.concatenate([rng.choice(np.flatnonzero(tasks == t), 60, replace=False) for t in EVAL_TASKS])
def heldout_top(z, k=1):
    out = []
    for t in EVAL_TASKS:
        qi = q[tasks[q] == t]; others = np.flatnonzero(tasks != t)
        s = z[qi] @ z[others].T; v, i = s.topk(5, dim=1)
        pick = torch.as_tensor(others)[i]
        out.append((v, pick, qi))
    return out
rawtop = torch.cat([v[:, 0] for v, _, _ in heldout_top(raw_z)])
frac = float((rawtop >= 0.965).float().mean()); print(f"raw: share of held-out top-1 cosines >= 0.965: {frac:.2f}")
z = keys["twin v2"]
res = heldout_top(z)
# rerank pick with noisy plan, report its cosine
g = torch.Generator().manual_seed(0)
cos = []; good = []
for v, pick, qi in res:
    plan = torch.nn.functional.normalize(xyz[qi] + 0.6 * torch.randn(len(qi), 3, generator=g), dim=-1)
    r = (plan.unsqueeze(1) * xyz[pick]).sum(-1).argmax(1)
    cos.append(v[torch.arange(len(qi)), r]); good.append((xyz[qi] * xyz[pick[torch.arange(len(qi)), r]]).sum(-1))
cos = torch.cat(cos); good = torch.cat(good)
thr = float(torch.quantile(cos, 1 - frac)); print(f"twin v2 rerank-pick cosine threshold with same pass share: {thr:.3f}")
for t in (thr - 0.05, thr, thr + 0.05):
    m = cos >= t; print(f"  cut {t:.3f}: pass {m.float().mean():.0%}  agreement pass {good[m].mean():.2f} vs blocked {good[~m].mean():.2f}")
print("cos quantiles", [round(float(torch.quantile(cos, p)), 3) for p in (0.05, 0.25, 0.5, 0.75, 0.95)])
