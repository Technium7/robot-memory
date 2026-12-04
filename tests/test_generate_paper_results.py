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
