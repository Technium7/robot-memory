"""Test sweep planning and recovery without launching the CUDA evaluator."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_diffusion_steps as sweep


@pytest.fixture
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "results"
    monkeypatch.setattr(sweep, "OUTPUT", root)
    monkeypatch.setenv("DATA_DIR", str(sweep.ROOT / "data"))
    monkeypatch.setenv("RESULTS_DIR", str(root))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    return root


def invoke(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_diffusion_steps.py", *argv])
    return sweep.main()


@pytest.mark.parametrize("stage,counts", [
    ("smoke", (2, 3, 36)),
    ("pilot", (8, 25, 1600)),
    ("full", (35, 100, 28000)),
])
def test_frozen_plan_counts(output_root, monkeypatch, stage, counts):
    assert invoke(monkeypatch, stage, "--plan-only") == 0
    plan = sweep.read_json(output_root / stage / "plan.json")
    n_tasks, per_task, rollouts = counts
    assert len(plan["tasks"]) == n_tasks
    assert len(set(plan["tasks"])) == n_tasks
    assert {len(ids) for ids in plan["episodes"].values()} == {per_task}
    assert n_tasks * per_task * len(plan["steps"]) * len(plan["arms"]) == rollouts
    assert all(scene["seed"] == scene["noise_seed"] for ids in plan["episodes"].values() for scene in ids.values())
    assert not (output_root / stage / "metadata.json").exists()


def test_changed_episode_set_requires_a_new_directory(output_root, monkeypatch):
    assert invoke(monkeypatch, "smoke", "--plan-only") == 0
    with pytest.raises(SystemExit, match="plan changed"):
        invoke(monkeypatch, "smoke", "--offset", "1", "--plan-only")


def test_condition_order_is_deterministic_and_counterbalanced():
    tasks = ["a", "b", "c", "d", "e", "f", "g", "h"]
    budgets = [10, 8, 6, 4]
    order = sweep.execution_order(tasks, budgets)
    assert order == sweep.execution_order(tasks, budgets)
    assert set(order) == {(task, steps, arm) for task in tasks for steps in budgets for arm in sweep.ARMS}
    assert len(order) == 64
    assert len({(steps, arm) for _, steps, arm in order[::8]}) == 8


def test_torn_tail_requires_explicit_recovery(tmp_path):
    path = tmp_path / "results.jsonl"
    good = b'{"episode_id":"complete"}\n'
    torn = b'{"episode_id":"interrupted'
    path.write_bytes(good + torn)
    with pytest.raises(SystemExit, match="Invalid JSONL"):
        sweep.read_rows(path)
    assert sweep.read_rows(path, repair_tail=True) == [{"episode_id": "complete"}]
    assert path.read_bytes() == good
    assert next(tmp_path.glob("results.jsonl.torn-*")).read_bytes() == torn


def test_recovery_preserves_complete_unterminated_row(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text('{"episode_id":"complete"}')
    assert sweep.read_rows(path, repair_tail=True) == [{"episode_id": "complete"}]
    assert path.read_bytes().endswith(b"\n")


def test_middle_corruption_is_fatal_even_on_resume(tmp_path):
    path = tmp_path / "results.jsonl"
    data = b'{"episode_id":"a"}\nbad\n{"episode_id":"b"}\n'
    path.write_bytes(data)
    with pytest.raises(SystemExit, match="Invalid JSONL"):
        sweep.read_rows(path, repair_tail=True)
    assert path.read_bytes() == data


def test_resume_rejects_duplicate_wrong_steps_and_incomplete_rows(tmp_path):
    task, episode, steps, arm = "fixture-v3", "episode", 4, "base"
    scene = {"seed": 5, "noise_seed": 5, "config_fingerprint": "fixture"}
    plan = {"episodes": {task: {episode: scene}}}
    path = tmp_path / "result.jsonl"
    row = {
        "episode_id": episode, **scene, "flow_run_id": sweep.run_id(plan, task, steps, arm),
        "num_flow_steps": steps, "success": False, "n_steps": 20, "wall_seconds": 1.0,
        "n_replans": 1, "flow_plans": [{}], "denoiser_calls": steps, "prefix_calls": 1,
        "extra_backbone_calls": 0,
    }

    def check(rows, error=None):
        path.write_text("".join(json.dumps(record) + "\n" for record in rows))
        if error:
            with pytest.raises(SystemExit, match=error):
                sweep.validated_rows(path, plan, task, steps, arm)
        else:
            assert sweep.validated_rows(path, plan, task, steps, arm) == {episode: row}

    check([row])
    check([row, row], "Duplicate episode")
    check([dict(row, num_flow_steps=10)], "Incompatible resume row")
    check([dict(row, noise_seed=99)], "Incompatible resume row")
    check([dict(row, flow_plans=[])], "Invalid completed result")
    check([dict(row, success=1)], "Invalid completed result")


def test_worker_interrupt_leaves_completed_episode_for_resume(tmp_path):
    import os

    path = tmp_path / "result.jsonl"
    log_path = tmp_path / "worker.log"
    script = (
        "import json, os, sys, time\n"
        "with open(sys.argv[1], 'a') as out:\n"
        "    out.write(json.dumps({'episode_id': sys.argv[2]}) + '\\n')\n"
        "    out.flush()\n"
        "    os.fsync(out.fileno())\n"
        "print('fixture ' + sys.argv[2] + ' seed 5: success=False', flush=True)\n"
        "if sys.argv[2] == 'first': time.sleep(60)\n"
    )

    def interrupt(episode):
        assert episode == "first"
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sweep.run_condition([sys.executable, "-c", script, str(path), "first"], dict(os.environ),
                            log_path, "fixture ", interrupt)
    assert sweep.read_rows(path) == [{"episode_id": "first"}]
    completed = []
    assert sweep.run_condition([sys.executable, "-c", script, str(path), "second"], dict(os.environ),
                               log_path, "fixture ", completed.append) == 0
    assert completed == ["second"]
    assert sweep.read_rows(path) == [{"episode_id": "first"}, {"episode_id": "second"}]


def test_output_guard_rejects_symlink_alias(tmp_path):
    out = tmp_path / "sweep"
    out.mkdir()
    historical = tmp_path / "historical.jsonl"
    historical.write_bytes(b"published results")
    alias = out / "condition.jsonl"
    alias.symlink_to(historical)
    with pytest.raises(SystemExit, match="redirected sweep output"):
        sweep.safe_output(out, alias)
    assert historical.read_bytes() == b"published results"


@pytest.mark.parametrize("asset_name", ["CHECKPOINT", "BANK", "CONFIG"])
def test_changed_asset_fingerprint_rejects_same_directory(output_root, monkeypatch, asset_name):
    assert invoke(monkeypatch, "smoke", "--plan-only") == 0
    original_digest = sweep.digest
    changed = getattr(sweep, asset_name)
    monkeypatch.setattr(sweep, "digest", lambda path: "changed" if path == changed else original_digest(path))
    with pytest.raises(SystemExit, match="plan changed"):
        invoke(monkeypatch, "smoke", "--plan-only")


def test_preflight_stop_on_failure_and_resume(output_root, monkeypatch):
    monkeypatch.setattr(sweep, "validate_assets", lambda *_: {
        "policy_snapshot": "/fixture/snapshot", "hf_revisions": {},
    })
    monkeypatch.setattr(sweep, "assert_worker_assets", lambda *_: None)
    flags = ("smoke", "--tasks", "assembly-v3", "--steps", "10", "4", "--limit", "2")
    assert invoke(monkeypatch, *flags, "--preflight") == 0
    run = output_root / "smoke"
    plan = sweep.read_json(run / "metadata.json")
    assert not (run / "progress.json").exists()
    attempted = []
    injected_failure = True

    def worker(command, env, log, prefix, on_episode, lock_fds):
        nonlocal injected_failure
        task, arm, steps = (command[command.index(key) + 1] for key in ("--task", "--methods", "--num-flow-steps"))
        steps = int(steps)
        identity = command[command.index("--flow-run-id") + 1]
        attempted.append((task, steps, arm))
        path = sweep.result_path(run, task, steps, arm)
        prior = sweep.validated_rows(path, plan, task, steps, arm)
        for eid, scene in plan["episodes"][task].items():
            if eid in prior:
                continue
            row = {
                "episode_id": eid, **scene, "flow_run_id": identity,
                "num_flow_steps": steps, "success": False, "n_steps": 20, "wall_seconds": .1,
                "n_replans": 1, "flow_plans": [{}], "denoiser_calls": steps, "prefix_calls": 1,
                "extra_backbone_calls": 0,
            }
            with path.open("a") as out:
                out.write(json.dumps(row) + "\n")
            on_episode(eid)
            if injected_failure:
                injected_failure = False
                return 1
        sweep.write_json(path.with_suffix(".json"), {"n_episodes": plan["limit"], "n_success": 0, "flow_run_id": identity})
        return 0

    monkeypatch.setattr(sweep, "run_condition", worker)
    assert invoke(monkeypatch, *flags) == 1
    assert len(attempted) == 1
    assert sweep.read_json(run / "progress.json")["completed_episodes"] == 1
    with pytest.raises(SystemExit, match="--resume"):
        invoke(monkeypatch, *flags)
    assert invoke(monkeypatch, *flags, "--resume") == 0
    assert len(attempted) == 5
    assert sweep.read_json(run / "progress.json")["completed_episodes"] == 8
    assert invoke(monkeypatch, *flags, "--resume") == 0
    assert len(attempted) == 5
