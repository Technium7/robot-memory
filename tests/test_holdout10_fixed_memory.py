"""The fixed-memory runner reuses published logs and keeps the frozen RTS winner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from eval_ema_holdout10_one_memory import EPISODES, _held_out  # noqa: E402
from eval_holdout10_fixed_memory import (  # noqa: E402
    FROZEN_THRESHOLD,
    MEMORY_METHODS,
    PRIMARY_SEED,
    PRIMARY_SIZE,
    RTS_METHODS,
    load_frozen_config,
    published_config,
    reused_log,
    run_jobs,
)
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402


def test_jobs_run_primary_rts_before_low_memory_and_skip_reused_960d():
    held = _held_out()
    jobs = run_jobs(held)
    primary = [job for job in jobs if job[0] == 0]
    assert len(primary) == len(held) * len(RTS_METHODS)
    assert {job[2] for job in primary} == set(RTS_METHODS)
    assert all(job[3] == PRIMARY_SIZE and job[4] == PRIMARY_SEED for job in primary)
    assert jobs.index(primary[-1]) < jobs.index(next(job for job in jobs if job[0] == 1))
    assert not any(job[2] == "ours_960d" and job[4] == PRIMARY_SEED for job in jobs)
    assert not any(job[3] == PRIMARY_SIZE and job[4] != PRIMARY_SEED for job in jobs)
    low = [job for job in jobs if job[0] == 1]
    assert any(job[2] == "ours_pca8" and job[3] == 1 and job[4] == 0 for job in low)
    assert any(job[2] == "ours_960d" and job[4] == 1 for job in low)
    assert {job[2] for job in low} == set(MEMORY_METHODS)


def test_frozen_and_published_configs_match_the_audit():
    frozen = load_frozen_config()
    assert frozen["top_k"] == 5
    assert frozen["dtw_filter"] is False
    assert frozen["adaptive_t0"] is False
    assert frozen["t0"] == 0.6
    assert abs(frozen["threshold"] - FROZEN_THRESHOLD) < 1e-12
    published = published_config()
    assert published["top_k"] == 10
    assert published["threshold"] == 0.9992
    assert published["dtw_filter"] is True
    assert published["adaptive_t0"] is True
    assert published["tau"] == 0.0002


def test_reused_logs_share_the_online_eval_seeds():
    task = _held_out()[0]
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    online = list(manifest["roles"]["online_eval"])[:EPISODES]
    base = _complete(reused_log("base", PRIMARY_SIZE, PRIMARY_SEED, task), online)
    pca = _complete(reused_log("ours_pca8", PRIMARY_SIZE, PRIMARY_SEED, task), online)
    full = _complete(reused_log("ours_960d", PRIMARY_SIZE, PRIMARY_SEED, task), online)
    small = _complete(reused_log("ours_960d", 1, PRIMARY_SEED, task), online)
    assert base is not None and pca is not None and full is not None and small is not None
    assert [row["episode_id"] for row in base] == online
    assert [row["episode_id"] for row in pca] == online
    assert [row["episode_id"] for row in full] == online
    assert full[0]["method"] == "intention_k3"
    assert full[0]["embedding_dim"] == 960
    assert pca[0]["encoder"] == "pca8"
    assert reused_log("ours_960d", 1, 1, task) is None
    assert reused_log("rts_calibrated", PRIMARY_SIZE, PRIMARY_SEED, task) is None
    pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
    published = load_bank(holdout_root() / "e50_full_h" / "banks" / f"{task}_e50.npz")
    from robot_memory.continual import nested_memory_episodes

    unique = list(dict.fromkeys(pool["episode_id"]))
    drawn = nested_memory_episodes(unique, [50], 0)[50]
    assert set(published["episode_id"]) == set(drawn)
    selection = json.loads((holdout_root() / "selection.json").read_text())
    assert task in selection["held_out"]
