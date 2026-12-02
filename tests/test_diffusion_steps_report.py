"""Exercise complete, partial, and malformed sweep analysis without CUDA."""

import hashlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_diffusion_steps as report
    import run_diffusion_steps as run

    output = tmp_path / "output"
    output.mkdir()
    plan = {
        "stage": "pilot", "tasks": ["task-a", "task-b"], "steps": [10, 4],
        "arms": list(run.ARMS), "tiers": {"task-a": "easy", "task-b": "hard"},
        "calibration": {"task-a": "0.2", "task-b": "0.2"},
        "protocol": {"execute": 20, "audit_noise": False},
        "runtime": {"warmup_replans_per_task_arm": 1},
        "episodes": {
            task: {f"{task}-{i}": {"seed": i, "noise_seed": i, "config_fingerprint": f"scene-{i}"}
                   for i in (1, 2)}
            for task in ("task-a", "task-b")
        },
    }

    def populate():
        run.write_json(output / "metadata.json", plan)
        for steps in plan["steps"]:
            grid = [1 - i / steps for i in range(steps)]
            for arm, label in run.ARMS.items():
                memory = arm == "last_h"
                for task in plan["tasks"]:
                    rows = []
                    for episode_id, scene in plan["episodes"][task].items():
                        row = {
                            "episode_id": episode_id, **scene,
                            "success": memory or (steps == 10 and episode_id != "task-a-2"),
                            "n_steps": 21, "sum_reward": 0.5, "max_reward": 0.3,
                            "flow_run_id": run.run_id(plan, task, steps, arm), "num_flow_steps": steps,
                            "n_replans": 2, "denoiser_calls": steps * 2, "prefix_calls": 2,
                            "extra_backbone_calls": 0, "n_steered_chunks": 2 if memory else None,
                            "flow_time_grid": grid, "wall_seconds": 2,
                            "environment_reset_seconds": 0.2, "environment_step_seconds": 0.7,
                            "peak_cuda_allocated_bytes": 1500,
                            "flow_plans": [
                                {
                                    "warmup": scene["seed"] == 1 and i == 0,
                                    "noise_draws": 1, "denoiser_calls": steps,
                                    "prefix_calls": 1, "extra_backbone_calls": 0,
                                    "inference_seconds": steps / 1000,
                                    "denoise_seconds": steps / 2000,
                                    "retrieval_seconds": 0.001 if memory else 0,
                                    "prefix_weights": [t ** 0.2 if memory else 0 for t in grid],
                                    "retrieval_cosine": 1 if memory else None,
                                    "steering_schedule": "pow:0.2" if memory else None,
                                    "times": grid,
                                    "noise_sha256": hashlib.sha256(f"{episode_id}-{i}".encode()).hexdigest(),
                                }
                                for i in range(2)
                            ],
                        }
                        rows.append(row)
                    path = run.result_path(output, task, steps, arm)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    if steps == 10:
                        path = tmp_path / "reference" / task / f"{label}.jsonl"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        monkeypatch.setattr(report, "REFERENCE", tmp_path / "reference")

    return report, run, output, plan, populate


def test_complete_report_recovers_matched_contrasts_and_timings(sweep):
    report, _, output, plan, populate = sweep
    populate()
    summary = report.summarize(output, plan, 30)
    assert summary["coverage_complete"]
    assert summary["completed_rollouts"] == 16
    assert summary["arms"]["10:base"]["task_macro_success"] == 0.75
    assert summary["arms"]["10:base"]["latency_samples"] == 6
    assert summary["arms"]["4:last_h"]["retrieval_ms_p95"] == 1
    assert summary["arms"]["4:last_h"]["environment_step_seconds_mean"] == 0.7
    contrast = summary["comparisons"]["4:practical_tradeoff"]
    assert contrast["macro"]["difference"] == 0.25
    assert contrast["median_latency_ratio_to_base10"] == 0.4
    assert summary["comparisons"]["4:sensitivity_interaction"]["macro"]["difference"] == 0.75
    assert "Completed 16 of 16 planned rollouts." in report.markdown(summary)


def test_incomplete_report_uses_common_episodes_and_exits_if_required(sweep, monkeypatch):
    report, run, output, plan, populate = sweep
    populate()
    path = run.result_path(output, "task-a", 4, "last_h")
    path.write_text(path.read_text().splitlines()[0] + "\n")
    summary = report.summarize(output, plan, 10)
    assert not summary["coverage_complete"]
    assert summary["completed_rollouts"] == 15
    assert summary["arms"]["10:base"]["episodes"] == 3
    assert summary["arms"]["10:base"]["task_macro_success"] == 1.0
    assert summary["coverage"]["task-a"]["missing"]["4:last_h"] == ["task-a-2"]
    monkeypatch.setattr(sys, "argv", ["report", str(output), "--no-plots", "--draws", "10", "--require-complete"])
    with pytest.raises(SystemExit, match="coverage is incomplete"):
        report.main()
    assert (output / "analysis.json").exists()


@pytest.mark.parametrize("field, value, message", [
    ("inference_seconds", -1, "inference_seconds"),
    ("retrieval_seconds", float("nan"), "retrieval_seconds|malformed JSON"),
    ("denoiser_calls", 3, "unexpected call counts"),
    ("prefix_weights", [0, 0, 0, 0], "steering schedule or weights"),
])
def test_malformed_measurement_cannot_enter_summary(sweep, field, value, message):
    report, run, output, plan, populate = sweep
    populate()
    path = run.result_path(output, "task-a", 4, "last_h")
    rows = run.read_rows(path)
    rows[0]["flow_plans"][0][field] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(SystemExit, match=message):
        report.summarize(output, plan, 10)


def test_missing_initial_warmup_is_rejected(sweep):
    report, run, output, plan, populate = sweep
    populate()
    path = run.result_path(output, "task-a", 10, "base")
    rows = run.read_rows(path)
    rows[0]["flow_plans"][0]["warmup"] = False
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(SystemExit, match="Missing initial warm-up markers"):
        report.summarize(output, plan, 10)


def test_smoke_requires_all_rollouts_and_matching_noise(sweep, monkeypatch):
    report, run, output, plan, populate = sweep
    plan["stage"] = "smoke"
    plan["protocol"]["audit_noise"] = True
    populate()
    run.write_json(output / "progress.json", {"status": "complete"})
    failure_path = output / "failed_conditions.json"
    run.write_json(failure_path, [{"resolved": True}])
    summary = report.summarize(output, plan, 10)
    assert summary["smoke_checks"]["passed"]
    assert summary["smoke_checks"]["fully_paired_first_replans"] == 4
    assert len(summary["smoke_checks"]["published_10_step_comparison"]) == 8
    run.write_json(failure_path, [{"resolved": False}])
    assert not report.summarize(output, plan, 10)["smoke_checks"]["passed"]
    run.write_json(failure_path, [{"resolved": True}])
    path = run.result_path(output, "task-a", 4, "last_h")
    rows = run.read_rows(path)
    rows[0]["flow_plans"][1]["noise_sha256"] = "a" * 64
    path.write_text(json.dumps(rows[0]) + "\n")
    monkeypatch.setattr(sys, "argv", ["report", str(output), "--no-plots", "--draws", "10"])
    with pytest.raises(SystemExit, match="Smoke protocol audit failed"):
        report.main()
    summary = run.read_json(output / "analysis.json")
    assert not summary["smoke_checks"]["passed"]
    assert len(summary["smoke_checks"]["noise_mismatches"]) == 1


def test_runtime_projection_separates_rollout_time_and_worker_overhead(sweep):
    report, _, _, _, _ = sweep
    plan = {"stage": "pilot", "tasks": list(range(8)), "steps": [10, 8, 6, 4], "limit": 25}
    arms = {str(i): {"episode_wall_seconds_total": 200} for i in range(8)}
    attempts = [{"elapsed_seconds": 27, "completed_episodes": 25, "exit_code": 0, "interrupted": False}] * 64
    projection = report.project_full_runtime(plan, arms, 1600, {"condition_attempts": attempts})
    assert projection["rollout_hours"] == pytest.approx(28000 / 3600)
    assert projection["worker_overhead_hours"] == pytest.approx(2 * 280 / 3600)
    assert projection["total_hours"] == pytest.approx(28560 / 3600)
    assert report.project_full_runtime(plan, arms, 1599, None) is None
