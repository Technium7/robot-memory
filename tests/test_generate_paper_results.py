import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pca8_e100_complete_macro():
    payload = json.loads(
        (ROOT / "results" / "general_task_benchmark" / "pca8_e100_holdout" / "summary.json").read_text()
    )
    assert payload["complete"] is True
    rates = [row["e100"]["success_rate"] for row in payload["tasks"]]
    assert len(rates) == 10
    assert abs(sum(rates) / len(rates) - 0.702) < 1e-9


def test_reduced_step_pilot_macros_from_jsonl():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from generate_paper_results import load_reduced_step_pilot

    payload = load_reduced_step_pilot()
    assert payload["complete"] is True
    assert payload["n_rollouts"] == 1600
    expected = {
        "10:base": (0.335, 335.0),
        "10:last_h": (0.525, 338.5),
        "8:base": (0.340, 280.0),
        "8:last_h": (0.525, 289.7),
        "6:base": (0.330, 236.4),
        "6:last_h": (0.545, 246.8),
        "4:base": (0.365, 188.1),
        "4:last_h": (0.545, 197.8),
    }
    for key, (success, p50) in expected.items():
        assert abs(payload["macros"][key]["success"] - success) < 1e-9
        assert abs(payload["macros"][key]["latency_ms_p50"] - p50) < 0.05


def test_method_compare_macros_match_committed_summary():
    payload = json.loads(
        (ROOT / "results" / "general_task_benchmark" / "pca8_e50_method_compare" / "summary.json").read_text()
    )
    assert payload["complete"] is True
    rows = payload["tasks"]
    remaining = [row for row in rows if row["split"] == "remaining"]
    all_default = sum(row["default"]["success_rate"] for row in rows) / len(rows)
    rem_default = sum(row["default"]["success_rate"] for row in remaining) / len(remaining)
    assert abs(all_default - 0.573) < 1e-9 or round(all_default, 3) == 0.573
    assert round(rem_default, 3) == 0.526
    assert len(remaining) == 25
    assert len(rows) == 35
