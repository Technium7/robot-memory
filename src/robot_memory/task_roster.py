"""Frozen Meta-World roster for the general-task compressor benchmark.

Difficulty is the frozen policy's unsteered success rate:

- easy: above 80%, compressor training only
- medium: 50% through 80%
- hard: 20% up to, but not including, 50%
- very hard: below 20%

The 35 evaluation tasks are the lists below. They are not recomputed when a
later run is higher or lower. Stage-1 labeled 16 tasks too easy, including
``push-wall-v3`` at 9/10. The longer 100-episode push-wall baseline is 75/100,
so that task stays in medium and the compressor-only easy set is the other 15.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MEDIUM_TASKS = (
    "hand-insert-v3",
    "plate-slide-v3",
    "stick-push-v3",
    "sweep-into-v3",
    "drawer-open-v3",
    "bin-picking-v3",
    "coffee-push-v3",
    "disassemble-v3",
    "push-v3",
    "sweep-v3",
    "window-open-v3",
    "assembly-v3",
    "door-lock-v3",
    "reach-wall-v3",
    "push-back-v3",
    "push-wall-v3",
)

HARD_TASKS = (
    "box-close-v3",
    "handle-pull-v3",
    "peg-insert-side-v3",
    "stick-pull-v3",
    "basketball-v3",
    "dial-turn-v3",
    "faucet-close-v3",
    "hammer-v3",
    "shelf-place-v3",
    "coffee-pull-v3",
    "peg-unplug-side-v3",
    "pick-place-wall-v3",
    "plate-slide-back-v3",
)

VERY_HARD_TASKS = (
    "handle-pull-side-v3",
    "pick-out-of-hole-v3",
    "soccer-v3",
    "lever-pull-v3",
    "pick-place-v3",
    "reach-v3",
)

EVAL_TASKS = MEDIUM_TASKS + HARD_TASKS + VERY_HARD_TASKS

# Success rates from reports/kiran_wsl/task_survey/summary.csv (5 scenes x 2 noises).
SURVEY_STAGE1_SUCCESS = {
    "handle-pull-side-v3": 0.0,
    "pick-out-of-hole-v3": 0.0,
    "soccer-v3": 0.0,
    "lever-pull-v3": 0.1,
    "pick-place-v3": 0.1,
    "reach-v3": 0.1,
    "box-close-v3": 0.2,
    "handle-pull-v3": 0.2,
    "peg-insert-side-v3": 0.2,
    "stick-pull-v3": 0.2,
    "basketball-v3": 0.3,
    "dial-turn-v3": 0.3,
    "faucet-close-v3": 0.3,
    "hammer-v3": 0.3,
    "shelf-place-v3": 0.3,
    "coffee-pull-v3": 0.4,
    "peg-unplug-side-v3": 0.4,
    "pick-place-wall-v3": 0.4,
    "plate-slide-back-v3": 0.4,
    "push-back-v3": 0.4,
    "hand-insert-v3": 0.5,
    "plate-slide-v3": 0.5,
    "stick-push-v3": 0.5,
    "sweep-into-v3": 0.5,
    "drawer-open-v3": 0.6,
    "bin-picking-v3": 0.7,
    "coffee-push-v3": 0.7,
    "disassemble-v3": 0.7,
    "push-v3": 0.7,
    "sweep-v3": 0.7,
    "window-open-v3": 0.7,
    "assembly-v3": 0.8,
    "door-lock-v3": 0.8,
    "reach-wall-v3": 0.8,
    "door-open-v3": 0.9,
    "push-wall-v3": 0.9,
    "window-close-v3": 0.9,
    "button-press-topdown-v3": 1.0,
    "button-press-topdown-wall-v3": 1.0,
    "button-press-v3": 1.0,
    "button-press-wall-v3": 1.0,
    "coffee-button-v3": 1.0,
    "door-close-v3": 1.0,
    "door-unlock-v3": 1.0,
    "drawer-close-v3": 1.0,
    "faucet-open-v3": 1.0,
    "handle-press-side-v3": 1.0,
    "handle-press-v3": 1.0,
    "plate-slide-back-side-v3": 1.0,
    "plate-slide-side-v3": 1.0,
}

# Stage-2 is 20 scenes x 3 noises. It does not replace the frozen tier.
SURVEY_STAGE2_SUCCESS = {
    "plate-slide-back-v3": 0.25,
    "shelf-place-v3": 0.2833333333333333,
    "coffee-pull-v3": 0.35,
    "peg-unplug-side-v3": 0.38333333333333336,
    "pick-place-wall-v3": 0.4166666666666667,
    "hammer-v3": 0.48333333333333334,
    "hand-insert-v3": 0.5,
    "drawer-open-v3": 0.5666666666666667,
    "stick-push-v3": 0.5833333333333334,
    "push-back-v3": 0.6,
}

# The 100-episode unsteered push-wall run that moved the task into medium.
PUSH_WALL_LONG_BASELINE = {"task": "push-wall-v3", "successes": 75, "episodes": 100, "success_rate": 0.75}

REACH_HIGH_REWARD = 9.0
REACH_SURVEY_NOTE = (
    "Stage-1 reach-v3 was 1/10 successful. The survey notes say three unsuccessful "
    "episodes still reached a max reward of at least 9. The success signal used here "
    "is the environment success flag. Max reward is recorded beside it and is not "
    "treated as success."
)

EXPERIMENT_NAME = "general_task_benchmark"


def metaworld_task_table() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "third_party"
        / "lerobot"
        / "src"
        / "lerobot"
        / "envs"
        / "metaworld_config.json"
    )


def metaworld_task_names() -> tuple[str, ...]:
    payload = json.loads(metaworld_task_table().read_text())
    return tuple(sorted(payload["TASK_NAME_TO_ID"]))


ALL_TASKS = metaworld_task_names()
EASY_TASKS = tuple(task for task in ALL_TASKS if task not in EVAL_TASKS)
FROZEN_TIER = {
    **{task: "medium" for task in MEDIUM_TASKS},
    **{task: "hard" for task in HARD_TASKS},
    **{task: "very_hard" for task in VERY_HARD_TASKS},
    **{task: "easy" for task in EASY_TASKS},
}


def _check_roster() -> None:
    if len(ALL_TASKS) != 50:
        raise RuntimeError(f"Meta-World task table has {len(ALL_TASKS)} names, expected 50")
    if len(EVAL_TASKS) != 35 or len(set(EVAL_TASKS)) != 35:
        raise RuntimeError("the evaluation roster must be 35 unique tasks")
    if len(MEDIUM_TASKS) != 16 or len(HARD_TASKS) != 13 or len(VERY_HARD_TASKS) != 6:
        raise RuntimeError("tier sizes must be 16 medium, 13 hard, and 6 very hard")
    missing = [task for task in EVAL_TASKS if task not in ALL_TASKS]
    if missing:
        raise RuntimeError(f"evaluation tasks missing from Meta-World: {missing}")
    if len(EASY_TASKS) != 15:
        raise RuntimeError(f"expected 15 compressor-only tasks, found {len(EASY_TASKS)}")
    if set(FROZEN_TIER) != set(ALL_TASKS):
        raise RuntimeError("frozen tiers do not cover every Meta-World task")
    if "push-wall-v3" not in MEDIUM_TASKS or "reach-v3" not in VERY_HARD_TASKS:
        raise RuntimeError("push-wall and reach were not frozen in the requested tiers")


_check_roster()


def tier_of(task: str) -> str:
    if task not in FROZEN_TIER:
        raise KeyError(f"unknown Meta-World task {task!r}")
    return FROZEN_TIER[task]


def difficulty_tier(success_rate: float) -> str:
    """Map an unsteered success rate to a tier. This does not edit the frozen roster."""
    rate = float(success_rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"success rate must be in [0, 1], got {rate}")
    if rate > 0.80:
        return "easy"
    if rate >= 0.50:
        return "medium"
    if rate >= 0.20:
        return "hard"
    return "very_hard"


def tier_disagreements(measured: dict[str, float]) -> list[dict[str, Any]]:
    """Report measured tiers that differ from the frozen roster. Nothing is removed."""
    rows = []
    for task, rate in sorted(measured.items()):
        frozen = tier_of(task)
        measured_tier = difficulty_tier(rate)
        if measured_tier != frozen:
            rows.append(
                {
                    "task": task,
                    "frozen_tier": frozen,
                    "measured_tier": measured_tier,
                    "measured_success_rate": float(rate),
                }
            )
    return rows


def audit_reach_success(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate the environment success flag from a high shaped reward.

    ``records`` are episode dicts with ``success`` and ``max_reward``. Survey
    rows may also set ``kind``. Expert rows are ignored when ``kind`` is present.
    """
    episodes = []
    for record in records:
        kind = record.get("kind")
        if kind is not None and kind != "episode":
            continue
        if "success" not in record:
            continue
        episodes.append(record)
    failures = [record for record in episodes if not bool(record["success"])]
    high = [
        record
        for record in failures
        if float(record.get("max_reward") or 0.0) >= REACH_HIGH_REWARD
    ]
    successes = sum(bool(record["success"]) for record in episodes)
    return {
        "task": "reach-v3",
        "n_episodes": len(episodes),
        "n_success_flag": successes,
        "n_failures": len(failures),
        "n_failures_max_reward_at_least_9": len(high),
        "success_signal": "environment success flag",
        "high_reward_threshold": REACH_HIGH_REWARD,
        "survey_note": REACH_SURVEY_NOTE,
        "high_reward_failure_ids": [str(record.get("episode_id") or record.get("seed")) for record in high],
    }


def roster_document() -> dict[str, Any]:
    return {
        "experiment": EXPERIMENT_NAME,
        "frozen": True,
        "policy": "lerobot/smolvla_metaworld",
        "tiers": {
            "medium": list(MEDIUM_TASKS),
            "hard": list(HARD_TASKS),
            "very_hard": list(VERY_HARD_TASKS),
            "easy": list(EASY_TASKS),
        },
        "evaluation_tasks": list(EVAL_TASKS),
        "training_tasks": list(ALL_TASKS),
        "thresholds": {
            "easy": "above 0.80",
            "medium": "0.50 through 0.80",
            "hard": "0.20 up to but not including 0.50",
            "very_hard": "below 0.20",
        },
        "survey_stage1_success": SURVEY_STAGE1_SUCCESS,
        "survey_stage2_success": SURVEY_STAGE2_SUCCESS,
        "push_wall_long_baseline": PUSH_WALL_LONG_BASELINE,
        "reach_v3_audit": {
            "survey_note": REACH_SURVEY_NOTE,
            "kept_in_evaluation": True,
            "frozen_tier": "very_hard",
        },
        "notes": [
            "Stage-1 called 16 tasks too easy. push-wall-v3 was one of them at 9/10.",
            "The 100-episode push-wall baseline is 75/100, so the frozen tier is medium.",
            "The other 15 stage-1 easy tasks are used for compressor training and are not in the primary evaluation.",
            "Later measured rates are reported as disagreements. They do not drop a task.",
        ],
    }


def write_roster(path: Path) -> dict[str, Any]:
    document = roster_document()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
    return document
