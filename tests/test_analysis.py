from pathlib import Path

from robot_memory.analysis import summarize_eval_dir, write_summary_csv
from robot_memory.scene import positions_vary


def test_positions_vary_detects_a_change():
    records = [
        {"obj_init_pos": [0.0, 0.0, 0.0]},
        {"obj_init_pos": [0.1, 0.0, 0.0]},
    ]
    assert positions_vary(records) is True


def test_positions_vary_is_false_when_fields_match():
    records = [
        {"goal": [1.0, 2.0]},
        {"goal": [1.0, 2.0]},
    ]
    assert positions_vary(records) is False


def test_positions_vary_without_fields_is_unknown():
    assert positions_vary([{"seed": 1}, {"seed": 2}]) is None


def test_summarize_eval_dir_reads_measured_counts(tmp_path: Path):
    (tmp_path / "eval_info.json").write_text(
        '{"overall": {"n_episodes": 2, "n_success": 1, "pc_success": 50.0, "eval_s": 4.0, "eval_ep_s": 2.0}}'
    )
    (tmp_path / "run_metadata.json").write_text(
        '{"task": "push-wall-v3", "seed": 1000, "seed_end": 1001, "policy": "lerobot/smolvla_metaworld",'
        '"lerobot_commit": "abc", "versions": {"lerobot_commit": "abc", "packages": {"metaworld": "3.0.0"},'
        '"torch_version": "2.11.0+cu128"}}'
    )
    row = summarize_eval_dir(tmp_path)
    assert row is not None
    assert row["n_success"] == 1
    assert row["success_rate"] == 0.5
    assert row["policy"] == "lerobot/smolvla_metaworld"
    assert row["lerobot_commit"] == "abc"
    csv_path = tmp_path / "summary.csv"
    write_summary_csv([row], csv_path)
    assert "push-wall-v3" in csv_path.read_text()
