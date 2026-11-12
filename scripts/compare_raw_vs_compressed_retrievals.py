"""Do the compressed and raw keys retrieve the same memories?

Offline: every retrieval_test window of each eval task queries both banks
(same rows, same action chunks, only the key differs). Reports top-1 agreement
and how close each retrieved chunk is to the query's true future chunk.
Online: the first retrieval of each paired online episode (identical reset
observation in both arms) from the running raw_vs_compressed logs.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from robot_memory.paths import apply_default_env  # noqa: E402

apply_default_env()
from eval_kv_steering import _load_encoder  # noqa: E402
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.memory_bank import embed_rows, future_action_chunk, load_bank  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402

R = ROOT / "results/general_task_benchmark"
module = _load_encoder(R / "compressor", "last_h", "cpu", checkpoint_path=R / "compressor/checkpoints/general_last_h.pt")
torch.set_num_threads(4)

out = []
for task in EVAL_TASKS:
    comp = load_bank(R / "banks" / task / "m300.npz")
    raw = load_bank(R / "banks_raw" / task / "m300.npz")
    assert comp["episode_id"] == raw["episode_id"] and torch.equal(comp["action_chunk"], raw["action_chunk"])
    chunks = comp["action_chunk"]
    K = chunks.shape[1]
    ds = dataset_dir_for(task)
    manifest = json.loads((ds / "manifest.json").read_text())
    qf, qc = [], []
    for eid in manifest["roles"]["retrieval_test"]:
        ep = load_episode_arrays(ds, eid, "features_last_h")
        for row, t in enumerate(ep["timesteps"]):
            qf.append(ep["features"][row])
            qc.append(future_action_chunk(ep["actions_padded"], t, K))
    qf = torch.stack(qf).float()
    qc = torch.stack(qc).float()
    zc = F.normalize(embed_rows(module, "last_h", qf, "cpu"), dim=-1)
    zr = F.normalize(qf[:, -1] if qf.ndim == 3 else qf, dim=-1)
    ic = (zc @ F.normalize(comp["z"], dim=-1).T).argmax(-1)
    ir = (zr @ F.normalize(raw["z"], dim=-1).T).argmax(-1)
    # Distance of each arm's retrieved chunk to the query's true future chunk.
    D = torch.cat([(qc[i:i + 16, None] - chunks[None]).norm(dim=-1).mean(-1) for i in range(0, len(qc), 16)])  # (Q, rows) mean per-step L2
    ar = torch.arange(len(qf))
    dc, dr, best = D[ar, ic], D[ar, ir], D.min(-1).values
    rand = D.mean(-1)
    eps = comp["episode_id"]
    same_row = (ic == ir).float().mean().item()
    same_ep = sum(eps[a] == eps[b] for a, b in zip(ic.tolist(), ir.tolist())) / len(ic)
    out.append(dict(task=task, tier=tier_of(task), queries=len(qf), same_row=same_row, same_episode=same_ep,
                    err_comp=dc.mean().item(), err_raw=dr.mean().item(), err_oracle=best.mean().item(), err_random=rand.mean().item(),
                    comp_closer=(dc < dr).float().mean().item(), raw_closer=(dr < dc).float().mean().item()))
    print(json.dumps(out[-1]), flush=True)

# Online, first retrieval of each paired episode.
online = {}
for task in EVAL_TASKS:
    d = R / "raw_vs_compressed/pow0.5" / task
    rows = {}
    for arm, f in (("raw", "full_h_m300.jsonl"), ("comp", "last_h_m300.jsonl")):
        p = d / f
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r.get("retrieval") and r["retrieval"]["queries"]:
                    q = r["retrieval"]["queries"][0]
                    rows.setdefault(r["episode_id"], {})[arm] = (q["episode_ids"][0], q["timesteps"][0], q["indices"][0])
    pairs = [v for v in rows.values() if len(v) == 2]
    if pairs:
        online[task] = dict(n=len(pairs), same_row=sum(v["raw"][2] == v["comp"][2] for v in pairs) / len(pairs),
                            same_episode=sum(v["raw"][0] == v["comp"][0] for v in pairs) / len(pairs))
(ROOT / "reports" / "raw_vs_compressed" / "retrieval_agreement.json").write_text(json.dumps({"offline": out, "online_first_query": online}, indent=1))
print("ONLINE", json.dumps(online))
