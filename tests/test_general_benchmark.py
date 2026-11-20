"""Checks for the shared 50-task compressor and adaptive steering benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from robot_memory.adaptive_steering import (
    _alpha,
    alpha_from_success,
    gamma_schedule,
    probe_exponents,
    steering_exponent,
    steering_record,
)
from robot_memory.compressors import build_compressor, compressor_input
from robot_memory.contrastive import action_contrastive_loss, contrastive_block_mask
from robot_memory.general_benchmark import (
    append_unique_jsonl,
    assert_calibration_disjoint,
    assert_evaluation_bank,
    assert_roles_disjoint,
    deterministic_memory_ids,
    expected_sizes,
    next_collection_action,
    offline_retrieval_metrics,
    paired_eval_identity,
    pending_ids,
    read_jsonl,
    scan_saved_episode_ids,
)
from robot_memory.general_report import macro_by_tier, summarize_task_result, write_plots
from robot_memory.kv_cache import pool_hidden, pooled_prefix_output, prefill_prefix
from robot_memory.manifest import config_fingerprint, validate_manifest
from robot_memory.task_roster import (
    ALL_TASKS,
    EVAL_TASKS,
    audit_reach_success,
    difficulty_tier,
    tier_disagreements,
    tier_of,
)
from robot_memory.train_loop import (
    SplitTensors,
    TrainConfig,
    evaluate_retrieval_per_task,
    make_hierarchical_task_batches,
    train_compressor,
    uses_same_task_loss,
)


ROOT = Path(__file__).resolve().parents[1]


def _scene(index: int) -> dict:
    return {
        "obj_init_pos": [float(index), 0.2, 0.02],
        "_target_pos": [0.1, float(index), 0.02],
        "goal": [0.2, 0.3, float(index) / 100.0],
    }


def _manifest(task: str, roles: dict[str, int]) -> dict:
    episodes = {}
    role_ids = {role: [] for role in ("compressor_train", "compressor_val", "retrieval_test", "memory_pool", "online_eval")}
    index = 0
    for role, count in roles.items():
        for _ in range(count):
            index += 1
            episode_id = f"{task}-{index:06d}" if task != "push-wall-v3" else f"pw-{index:06d}"
            scene = _scene(index)
            version = 1 if task == "push-wall-v3" else 2
            episodes[episode_id] = {
                "episode_id": episode_id,
                "role": role,
                "task": task,
                "seed": 1000 + index,
                "success": True if role != "online_eval" else None,
                "has_demo": role != "online_eval",
                "n_steps": 20 if role != "online_eval" else 0,
                "config_fingerprint": config_fingerprint(scene, version=version, task=None if version == 1 else task),
                "scene": scene,
            }
            role_ids[role].append(episode_id)
    return {
        "task": task,
        "roles": role_ids,
        "episodes": episodes,
        "expected_sizes": {role: len(ids) for role, ids in role_ids.items()},
        "fingerprint_version": 1 if task == "push-wall-v3" else 2,
    }


class _PrefixModel:
    class _Config:
        use_cache = True

    config = _Config()

    def __init__(self):
        self.vlm_with_expert = self._Vlm()

    class _Vlm(nn.Module):
        def forward(self, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
            del attention_mask, position_ids, past_key_values, use_cache
            return [inputs_embeds[0] + 3, None], "cache"

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
        del images, img_masks, lang_tokens, lang_masks, state
        embeddings = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        pad = torch.tensor([[True, True, False]])
        attention = torch.zeros(1, 3, dtype=torch.bool)
        return embeddings, pad, attention


def test_prefix_output_matches_for_offline_and_online_paths():
    model = _PrefixModel()
    cache, mask, pooled = pooled_prefix_output(model, None, None, None, None, None)
    other_cache, other_mask, hidden = prefill_prefix(model, None, None, None, None, None)
    assert cache == other_cache == "cache"
    assert torch.equal(mask, other_mask)
    assert torch.allclose(pooled, pool_hidden(hidden, other_mask))
    offline = (ROOT / "scripts" / "extract_last_h.py").read_text()
    online = (ROOT / "src" / "robot_memory" / "retrieved_steering.py").read_text()
    assert "pooled_prefix_output" in offline
    assert "pooled_prefix_output" in online
    again, _, pooled_again = pooled_prefix_output(model, None, None, None, None, None)
    assert again == "cache"
    assert torch.equal(pooled, pooled_again)


def test_one_hidden_layer_checkpoint_reloads():
    module = build_compressor("last_h", n_layers=1, layer_dim=8, embedding_dim=4, mlp_hidden_layers=1)
    linears = [layer for layer in module.mlp.net if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linears] == [(8, 256), (256, 4)]
    features = torch.randn(3, 1, 8)
    before = module(compressor_input(features, "last_h")).detach()
    payload = {
        "encoder": "last_h",
        "state_dict": {key: value.detach().clone() for key, value in module.state_dict().items()},
        "n_layers": 1,
        "layer_dim": 8,
        "embedding_dim": 4,
        "mlp_hidden_layers": 1,
        "representation": "vlm_prefix_output",
    }
    loaded = build_compressor(
        payload["encoder"],
        n_layers=payload["n_layers"],
        layer_dim=payload["layer_dim"],
        embedding_dim=payload["embedding_dim"],
        mlp_hidden_layers=payload["mlp_hidden_layers"],
    )
    loaded.load_state_dict(payload["state_dict"])
    after = loaded(compressor_input(features, "last_h"))
    assert torch.allclose(before, after)
    assert payload["representation"] == "vlm_prefix_output"


def test_hierarchical_batches_keep_several_same_task_windows():
    tasks = []
    episode_ids = []
    timesteps = []
    names = ["push-wall-v3", "peg-insert-side-v3", "bin-picking-v3", "reach-v3"]
    for name in names:
        for episode in range(8):
            tasks.append(name)
            episode_ids.append(f"{name}-{episode}")
            timesteps.append(episode * 40)
    batches = make_hierarchical_task_batches(
        episode_ids,
        timesteps,
        tasks,
        np.random.default_rng(0),
        min_timestep_gap=16,
        tasks_per_batch=2,
        windows_per_task=2,
        rotation=0,
    )
    appearances = {name: 0 for name in names}
    for batch in batches:
        counts = {}
        for index in batch:
            counts[tasks[index]] = counts.get(tasks[index], 0) + 1
        assert set(counts) and len(counts) == 2
        for name, count in counts.items():
            assert count == 2
            appearances[name] += 1
            chosen = [index for index in batch if tasks[index] == name]
            assert len({episode_ids[index] for index in chosen}) == 2
            for left in chosen:
                for right in chosen:
                    if left >= right or episode_ids[left] != episode_ids[right]:
                        continue
                    assert abs(timesteps[left] - timesteps[right]) >= 16
    assert len(set(appearances.values())) == 1
    rotated = make_hierarchical_task_batches(
        episode_ids,
        timesteps,
        tasks,
        np.random.default_rng(0),
        min_timestep_gap=16,
        tasks_per_batch=2,
        windows_per_task=2,
        rotation=1,
    )
    assert [tasks[index] for index in batches[0]] != [tasks[index] for index in rotated[0]]


def test_soft_dtw_loss_ignores_other_tasks():
    generator = torch.Generator().manual_seed(0)
    embeddings = torch.nn.functional.normalize(torch.randn(4, 6, generator=generator), dim=-1)
    actions = torch.randn(4, 5, 3, generator=generator)
    tasks = ["assembly-v3", "assembly-v3", "soccer-v3", "soccer-v3"]
    mask = contrastive_block_mask(4, None, tasks, torch.device("cpu"))
    assert bool(mask[0, 2]) and bool(mask[0, 3])
    assert not bool(mask[0, 1])
    assert bool(torch.diagonal(mask).all())
    full, _ = action_contrastive_loss(embeddings, actions, tau_z=0.2, tau_a=1.0, task_ids=tasks)
    left, _ = action_contrastive_loss(embeddings[:2], actions[:2], tau_z=0.2, tau_a=1.0, task_ids=tasks[:2])
    right, _ = action_contrastive_loss(embeddings[2:], actions[2:], tau_z=0.2, tau_a=1.0, task_ids=tasks[2:])
    assert torch.allclose(full, 0.5 * (left + right), atol=1e-5)


def test_cross_task_loss_keeps_other_tasks_in_the_softmax():
    masked = TrainConfig(hierarchical_batches=True, same_task_loss=True)
    included = TrainConfig(hierarchical_batches=True, same_task_loss=False, cross_task_loss=True)
    assert uses_same_task_loss(masked)
    assert not uses_same_task_loss(included)
    generator = torch.Generator().manual_seed(1)
    embeddings = torch.nn.functional.normalize(torch.randn(4, 6, generator=generator), dim=-1)
    actions = torch.randn(4, 5, 3, generator=generator)
    tasks = ["assembly-v3", "assembly-v3", "soccer-v3", "soccer-v3"]
    same_task, _ = action_contrastive_loss(embeddings, actions, tau_z=0.2, tau_a=1.0, task_ids=tasks)
    cross_task, _ = action_contrastive_loss(embeddings, actions, tau_z=0.2, tau_a=1.0)
    assert not torch.allclose(same_task, cross_task)


def test_per_task_validation_does_not_build_a_cross_task_matrix(monkeypatch):
    calls = []

    def fake_dtw(left, right, **kwargs):
        calls.append((int(left.shape[0]), int(right.shape[0])))
        assert left.shape[0] <= 2
        assert right.shape[0] <= 3
        return torch.rand(left.shape[0], right.shape[0])

    monkeypatch.setattr("robot_memory.dtw.dtw_between", fake_dtw)
    monkeypatch.setattr("robot_memory.dtw.paired_dtw", lambda left, right: torch.rand(left.shape[0]))
    tasks = []
    episode_ids = []
    timesteps = []
    for task_index in range(6):
        for episode in range(5):
            for step in (0, 20):
                tasks.append(f"task-{task_index}")
                episode_ids.append(f"task-{task_index}-ep-{episode}")
                timesteps.append(step)
    count = len(tasks)
    embeddings = torch.nn.functional.normalize(torch.randn(count, 4), dim=-1)
    actions = torch.randn(count, 3, 2)
    metrics = evaluate_retrieval_per_task(
        embeddings,
        actions,
        episode_ids,
        timesteps,
        tasks,
        max_queries=2,
        max_references=3,
    )
    assert calls
    assert all(left * right <= 2 * 3 for left, right in calls)
    assert len(calls) == 6
    assert set(metrics["per_task"]) == {f"task-{index}" for index in range(6)}
    assert count > max(left for left, _right in calls)


def test_dataset_roles_do_not_leak_and_easy_roles_may_be_empty():
    easy = _manifest(
        "button-press-v3",
        {"compressor_train": 2, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 0, "online_eval": 0},
    )
    validate_manifest(easy, None)
    assert_roles_disjoint(easy)
    assert expected_sizes("button-press-v3")["memory_pool"] == 0
    leaked = _manifest(
        "button-press-v3",
        {"compressor_train": 2, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 1, "online_eval": 1},
    )
    leaked["roles"]["memory_pool"][0] = leaked["roles"]["compressor_train"][0]
    leaked["episodes"][leaked["roles"]["memory_pool"][0]]["role"] = "memory_pool"
    with pytest.raises(ValueError):
        validate_manifest(leaked, None)


def test_evaluation_bank_has_300_memory_demonstrations():
    roles = {
        "compressor_train": 1,
        "compressor_val": 1,
        "retrieval_test": 1,
        "memory_pool": 300,
        "online_eval": 1,
    }
    manifest = _manifest("reach-v3", roles)
    selected = deterministic_memory_ids(manifest, 300)
    assert selected == manifest["roles"]["memory_pool"][:300]
    bank = {
        "episode_id": [episode_id for episode_id in selected for _ in range(2)],
        "task_id": ["reach-v3"] * (300 * 2),
        "timestep": [0, 16] * 300,
    }
    assert_evaluation_bank(bank, manifest, "reach-v3", n_episodes=300)
    short = dict(bank)
    short["episode_id"] = bank["episode_id"][:-2]
    short["task_id"] = bank["task_id"][:-2]
    with pytest.raises(AssertionError):
        assert_evaluation_bank(short, manifest, "reach-v3", n_episodes=300)
    larger = _manifest("peg-insert-side-v3", {**roles, "memory_pool": 500})
    assert deterministic_memory_ids(larger, 300) == larger["roles"]["memory_pool"][:300]
    assert next_collection_action("peg-insert-side-v3", None) == "collect"


def test_existing_split_is_extended_not_reshuffled():
    sizes = expected_sizes("push-wall-v3")
    manifest = _manifest("push-wall-v3", {**sizes, "memory_pool": 50})
    assert next_collection_action("push-wall-v3", manifest) == "extend_memory"
    full = _manifest("push-wall-v3", sizes)
    assert next_collection_action("push-wall-v3", full) == "complete"
    oversized = _manifest("push-wall-v3", {**sizes, "memory_pool": 500})
    assert next_collection_action("push-wall-v3", oversized) == "select_existing_memory"
    broken = _manifest("push-wall-v3", {**sizes, "compressor_train": 10})
    with pytest.raises(ValueError, match="reshuffle"):
        next_collection_action("push-wall-v3", broken)


def test_steering_exponent_divides_by_cosine_and_clips_between_0_05_and_2():
    assert steering_exponent(0.0) == pytest.approx(0.05)
    assert steering_exponent(0.02) == pytest.approx(0.05)
    assert steering_exponent(0.02, cosine=0.5) == pytest.approx(0.05)
    assert steering_exponent(0.02, cosine=0.2) == pytest.approx(0.1)
    assert steering_exponent(0.8) == pytest.approx(0.8)
    assert steering_exponent(0.75, cosine=0.2) == pytest.approx(2.0)
    assert steering_exponent(1.0) == pytest.approx(1.0)
    assert steering_exponent(0.2, cosine=0.0) == pytest.approx(2.0)
    assert steering_exponent(0.2, cosine=-0.016) == pytest.approx(2.0)
    assert steering_exponent(0.0, cosine=-0.2) == pytest.approx(0.05)
    rates = [steering_exponent(value) for value in (0.0, 0.02, 0.25, 1.0)]
    assert rates == sorted(rates)
    assert all(0.05 <= value <= 2.0 for value in rates)
    assert gamma_schedule(0.0) == "pow:0.05000000"
    assert gamma_schedule(0.8) == "pow:0.80000000"
    assert steering_exponent(0.75, cosine=0.2, cap=4.0) == pytest.approx(3.75)
    assert steering_exponent(1.0, cosine=0.2, cap=4.0) == pytest.approx(4.0)
    assert steering_exponent(0.2, cosine=0.0, cap=4.0) == pytest.approx(4.0)


def test_shared_memory_defaults_use_fifty_episodes_per_task():
    from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, subset_bank
    from robot_memory.task_roster import EVAL_TASKS

    assert SHARED_EPISODES_PER_TASK == 50
    assert len(EVAL_TASKS) == 35
    bank = {
        "z": __import__("torch").zeros(4, 2),
        "action_chunk": __import__("torch").zeros(4, 3, 4),
        "timestep": __import__("numpy").asarray([0, 4, 0, 4], dtype=__import__("numpy").int32),
        "episode_id": ["a", "a", "b", "b"],
        "task_id": ["t", "t", "t", "t"],
    }
    subset = subset_bank(bank, ["b"])
    assert subset["episode_id"] == ["b", "b"]
    assert list(subset["timestep"]) == [0, 4]


def test_probe_exponents_are_half_the_prescribed_value_and_double():
    assert probe_exponents(0.4) == (0.2, 0.4, 0.8)
    prescribed = alpha_from_success(0.33)
    half, nominal, double = probe_exponents(prescribed)
    assert nominal == round(prescribed, 8)
    assert half == round(prescribed * 0.5, 8)
    assert double == round(prescribed * 2.0, 8)
    assert half < nominal < double


def test_adaptive_exponent_matches_anchors_and_stays_inside_soft_limits():
    assert alpha_from_success(0.33) == pytest.approx(0.5, abs=1e-6)
    assert alpha_from_success(0.75) == pytest.approx(2.0, abs=1e-6)
    assert 0.3 < alpha_from_success(0.0) < alpha_from_success(1.0) < 3.3
    assert _alpha(-20.0) == pytest.approx(0.3, abs=1e-6)
    assert _alpha(20.0) == pytest.approx(3.3, abs=1e-4)
    record = steering_record("reach-v3", 0, 60)
    assert record["alpha"] == pytest.approx(steering_exponent(0.0))
    assert record["beta"] == 1.0
    assert record["similarity_beta"] is False
    assert record["cosine_gamma"] is False


def math_isfinite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def test_base_and_steered_share_episode_ids_and_noise_seeds():
    base = [
        {"episode_id": "reach-v3-000001", "seed": 10, "noise_seed": 10, "success": False},
        {"episode_id": "reach-v3-000002", "seed": 11, "noise_seed": 11, "success": True},
    ]
    steered = [
        {"episode_id": "reach-v3-000001", "seed": 10, "noise_seed": 10, "success": True},
        {"episode_id": "reach-v3-000002", "seed": 11, "noise_seed": 11, "success": True},
    ]
    paired_eval_identity(base, steered)
    steered[1]["noise_seed"] = 99
    with pytest.raises(AssertionError):
        paired_eval_identity(base, steered)


def test_interrupted_logs_resume_without_duplicating(tmp_path: Path):
    log = tmp_path / "eval.jsonl"
    append_unique_jsonl(log, {"episode_id": "ep-1", "success": True}, "episode_id")
    assert pending_ids(["ep-1", "ep-2"], [row["episode_id"] for row in read_jsonl(log)]) == ["ep-2"]
    append_unique_jsonl(log, {"episode_id": "ep-2", "success": False}, "episode_id")
    with pytest.raises(ValueError, match="already"):
        append_unique_jsonl(log, {"episode_id": "ep-1", "success": False}, "episode_id")
    dataset = tmp_path / "dataset"
    for name in ("ep-1", "ep-2"):
        directory = dataset / "episodes" / name
        directory.mkdir(parents=True)
        (directory / "meta.json").write_text("{}\n")
    assert scan_saved_episode_ids(dataset) == ["ep-1", "ep-2"]
    assert scan_saved_episode_ids(dataset) == ["ep-1", "ep-2"]


def test_roster_keeps_reach_and_reports_tier_changes_without_dropping_tasks():
    assert len(ALL_TASKS) == 50
    assert len(EVAL_TASKS) == 35
    assert tier_of("reach-v3") == "very_hard"
    assert tier_of("push-wall-v3") == "medium"
    assert "reach-v3" in EVAL_TASKS
    audit = audit_reach_success(
        [
            {"kind": "episode", "success": False, "max_reward": 9.4, "seed": 1},
            {"kind": "episode", "success": False, "max_reward": 2.0, "seed": 2},
            {"kind": "episode", "success": True, "max_reward": 10.0, "seed": 3},
            {"kind": "expert", "success": True, "max_reward": 10.0, "seed": 1},
        ]
    )
    assert audit["n_success_flag"] == 1
    assert audit["n_failures_max_reward_at_least_9"] == 1
    assert audit["success_signal"] == "environment success flag"
    changes = tier_disagreements({"push-wall-v3": 0.9, "reach-v3": 0.0})
    assert {row["task"] for row in changes} >= {"push-wall-v3"}
    assert tier_of("reach-v3") == "very_hard"
    assert difficulty_tier(0.8) == "medium"
    assert difficulty_tier(0.2) == "hard"
    assert difficulty_tier(0.19) == "very_hard"


def test_calibration_seeds_stay_out_of_the_dataset_roles():
    manifest = _manifest(
        "soccer-v3",
        {"compressor_train": 2, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 1, "online_eval": 1},
    )
    seed = max(int(episode["seed"]) for episode in manifest["episodes"].values()) + 1000
    scene = _scene(9000)
    records = [
        {
            "seed": seed,
            "noise_seed": noise,
            "config_fingerprint": config_fingerprint(scene, version=2, task="soccer-v3"),
        }
        for noise in range(3)
    ]
    assert_calibration_disjoint(records, manifest)
    records[0]["seed"] = int(next(iter(manifest["episodes"].values()))["seed"])
    with pytest.raises(AssertionError):
        assert_calibration_disjoint(records, manifest)


def test_hierarchical_training_step_uses_same_task_validation():
    features = torch.zeros(16, 1, 8)
    actions = torch.zeros(16, 4, 2)
    tasks = []
    episode_ids = []
    timesteps = []
    for task_index, name in enumerate(("assembly-v3", "soccer-v3")):
        for episode in range(4):
            for step in (0, 20):
                row = len(tasks)
                tasks.append(name)
                episode_ids.append(f"{name}-{episode}")
                timesteps.append(step)
                features[row, 0, task_index] = 1.0
                actions[row, :, task_index] = float(episode + 1)
    split = SplitTensors(features, actions, episode_ids, timesteps, tasks)
    module = build_compressor("last_h", n_layers=1, layer_dim=8, embedding_dim=4)
    result = train_compressor(
        module,
        "last_h",
        split,
        split,
        TrainConfig(
            batch_size=4,
            max_epochs=1,
            early_stopping_patience=1,
            seed=1,
            tau_a=0.5,
            tau_z=0.2,
            min_timestep_gap=16,
            device="cpu",
            hierarchical_batches=True,
            tasks_per_batch=2,
            windows_per_task=2,
            per_task_validation=True,
            validation_queries=4,
            validation_references=8,
        ),
    )
    assert result["history"]
    assert result["history"][0]["loss"] is not None
    assert set(result["history"][0]["per_task"]) == {"assembly-v3", "soccer-v3"}


def test_report_macro_average_and_plots(tmp_path: Path):
    def episodes(task: str, successes: list[bool]):
        return [
            {"episode_id": f"{task}-{index}", "seed": index, "noise_seed": index, "success": success, "n_steps": 10}
            for index, success in enumerate(successes)
        ]

    rows = []
    specs = [
        ("push-wall-v3", [True, True, False, False], [True, True, True, False], 0.75, 2.0),
        ("peg-insert-side-v3", [False, False, True, False], [True, False, True, False], 0.33, 0.5),
        ("reach-v3", [False, False, False, False], [False, False, False, True], 0.0, alpha_from_success(0.0)),
    ]
    for task, base_bits, steered_bits, rate, exponent in specs:
        base = {"n_success": sum(base_bits), "n_episodes": 4, "success_rate": sum(base_bits) / 4, "episodes": episodes(task, base_bits)}
        steered = {
            "n_success": sum(steered_bits),
            "n_episodes": 4,
            "success_rate": sum(steered_bits) / 4,
            "episodes": episodes(task, steered_bits),
            "n_entries": 12,
        }
        steering = {
            "p_calibration": rate,
            "n_calibration_episodes": 60,
            "alpha": exponent,
            "memory_episodes": 300,
        }
        rows.append(
            summarize_task_result(
                task,
                base,
                steered,
                {"retrieval_dtw": 0.2, "recall_at_1": 0.4},
                steering,
            )
        )
    tiers = macro_by_tier(rows)
    assert set(tiers) == {"medium", "hard", "very_hard"}
    assert tiers["medium"]["n_tasks"] == 1
    paths = write_plots(rows, tmp_path)
    assert len(paths) == 4
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)


def test_offline_retrieval_scores_the_matching_action():
    bank_actions = torch.zeros(4, 3, 2)
    for index in range(4):
        bank_actions[index, :, 0] = float(index)
    queries = bank_actions[:2].clone()
    bank_embeddings = torch.nn.functional.normalize(bank_actions.mean(dim=1), dim=-1)
    query_embeddings = bank_embeddings[:2].clone()
    metrics = offline_retrieval_metrics(
        query_embeddings,
        queries,
        ["q0", "q1"],
        [0, 0],
        bank_embeddings,
        bank_actions,
        ["m0", "m1", "m2", "m3"],
        max_queries=2,
        max_references=4,
    )
    assert metrics["retrieval_dtw"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["recall_at_1"] == pytest.approx(1.0)


def test_attempt_log_helper_records_failures(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("collect_kv_episodes", ROOT / "scripts" / "collect_kv_episodes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "attempts.jsonl"
    module._log_attempt(path, {"task": "reach-v3", "seed": 3, "outcome": "expert_failed"})
    module._log_attempt(None, {"task": "reach-v3", "seed": 4, "outcome": "expert_failed"})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"task": "reach-v3", "seed": 3, "outcome": "expert_failed"}]
