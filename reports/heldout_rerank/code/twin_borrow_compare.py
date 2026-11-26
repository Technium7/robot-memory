import json, pathlib, collections
B = pathlib.Path(__file__).resolve().parents[3] / "results/general_task_benchmark"
TW = {"coffee-push":"coffee-pull","coffee-pull":"coffee-push","assembly":"disassemble","disassemble":"assembly",
      "plate-slide":"plate-slide-back","plate-slide-back":"plate-slide","stick-push":"stick-pull","stick-pull":"stick-push"}
ARMS = [("Original EMA (same-task loss)", B/"ema_conditions/exclude_task_m50"),
        ("Cross-task EMA, top-1", B/"heldout_borrowing/cross_task/exclude"),
        ("Cross-task EMA + rerank", B/"heldout_borrowing/cross_task_rerank5/exclude"),
        ("Twin v1 + rerank", B/"heldout_borrowing/cross_twin_rerank5/exclude"),
        ("Twin v2 + rerank", B/"heldout_borrowing/cross_twin2_rerank5/exclude")]
def load(d, t):
    p = d/f"{t}-v3.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []
ref = {t: [r["episode_id"] for r in load(ARMS[1][1], t)] for t in TW}
base = {}
for t in TW:
    rows = {json.loads(l)["episode_id"]: json.loads(l) for l in open(B/f"online/{t}-v3/base.jsonl")}
    base[t] = sum(rows[e]["success"] for e in ref[t] if e in rows)
out = {}
for name, d in ARMS:
    out[name] = {}
    for t, tw in TW.items():
        rows = {r["episode_id"]: r for r in load(d, t)}
        rows = [rows[e] for e in ref[t] if e in rows]
        ch = [s for r in rows for s in r.get("sources", [])]
        top1 = [x["top1_source_task"] for r in rows for x in r.get("rerank", [])]
        out[name][t] = dict(n=len(rows), succ=sum(r["success"] for r in rows),
                            twin=sum(s == f"{tw}-v3" for s in ch) / max(len(ch), 1),
                            top1twin=(sum(s == f"{tw}-v3" for s in top1) / len(top1)) if top1 else None)
print("base", base)
print(json.dumps(out, indent=0))
