"""Replay every bank episode's stored actions in its stored scene; save the real hand path, object and target positions."""
import json, sys, numpy as np, metaworld
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "src"))
from robot_memory.task_roster import EVAL_TASKS
from robot_memory.paths import apply_default_env
from robot_memory.tasks import dataset_dir_for
apply_default_env()
bank = np.load(R / "results/general_task_benchmark/compressor_ema/banks/shared_m50.npz", allow_pickle=True)
eps = sorted(set(map(str, bank["episode_id"])))
out = {}; bad = []
for t in EVAL_TASKS:
    d = dataset_dir_for(t)
    m = json.load(open(d / "manifest.json")); idx = json.load(open(d / "features_last_h/index.json"))["action_norm"]
    mean, std = np.array(idx["mean"])[:4], np.array(idx["std"])[:4]
    mt = metaworld.MT1(t, seed=0); env = mt.train_classes[t](); env.set_task(mt.train_tasks[0])
    for eid in [e for e in eps if e.startswith(t + "-")]:
        e = m["episodes"][eid]; z = np.load(d / "features_last_h" / f"{eid}.npz")
        a = np.clip(z["actions_norm"] * std + mean, -1, 1)
        env._freeze_rand_vec = True; env._last_rand_vec = np.array(e["scene"]["_last_rand_vec"])
        obs, _ = env.reset(); hand = [obs[:3].copy()]; obj = obs[4:7].copy()
        for i in range(len(a)):
            obs, r, te, tr, info = env.step(a[i]); hand.append(obs[:3].copy())
        if bool(info["success"]) != bool(e["success"]): bad.append(eid)
        out[eid] = dict(hand=np.array(hand, dtype=np.float32), obj=obj.astype(np.float32), target=np.array(e["scene"]["_target_pos"], dtype=np.float32),
                        grip=a[:, 3].astype(np.float32))
    print(t, "done", flush=True)
np.save(Path(__file__).with_name("hand_paths.npy"), out, allow_pickle=True)
print("episodes", len(out), "replay success mismatches", len(bad), bad[:10])
