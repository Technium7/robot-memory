#!/usr/bin/env python3
"""Online restricted-oracle, intention, and bounded-steering screens.

Replan 20 and a five-step prefix. The task exponent is ``clip(r, 0.05, 4)``
for every retrieval method, with no dependence on the candidate cosine.
Episode seeds match the smoothness screen. New JSONL files are written under
``results/cross_task_intent_retrieval`` and do not replace published runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.action_blend import BlendedRetriever  # noqa: E402
from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_steering import (  # noqa: E402
    DualPathOracleSteerer,
    IntentionProbeSteerer,
    IntentionReranker,
    RestrictedOracleSteerer,
)
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.online_oracle import LiveOracleSteerer  # noqa: E402
from robot_memory.oracle_selector import AsymmetricQueryEncoder, CandidateScorer, DistilledReranker  # noqa: E402
from robot_memory.intent_retrieval import AsymmetricCompressor  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _dimension_mask, _done, _silence_rollout_progress, _store_episode  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _spec(**overrides) -> dict:
    spec = {
        "replan": 20,
        "prefix": 5,
        "retrieval": "top1",
        "top_k": 1,
        "temperature": 1.0,
        "every": 1,
        "gripper": "both",
        "mask": "hard",
        "exponent": "base",
        "consensus": 0.0,
        "memory_scale": 1.0,
        "candidate_m": 20,
        "kind": "top1",
        "signal": "cosine",
        "blend": "top1",
        "abstain": False,
        "distance": "dtw",
    }
    spec.update(overrides)
    spec["duty_cycle"] = 0.0 if int(spec["prefix"]) == 0 else float(spec["prefix"]) / float(spec["replan"])
    return spec


ARMS = {
    "R1": _spec(kind="top1", retrieval="top1"),
    "R3": _spec(kind="top3", retrieval="uniform", top_k=3),
    "O3": _spec(kind="restricted", retrieval="oracle_top3", candidate_m=3),
    "O10": _spec(kind="restricted", retrieval="oracle_top10", candidate_m=10),
    "O20": _spec(kind="restricted", retrieval="oracle_top20", candidate_m=20),
    "O50": _spec(kind="restricted", retrieval="oracle_top50", candidate_m=50),
    "O100": _spec(kind="restricted", retrieval="oracle_top100", candidate_m=100),
    "O500": _spec(kind="restricted", retrieval="oracle_top500", candidate_m=500),
    "O1000": _spec(kind="restricted", retrieval="oracle_top1000", candidate_m=1000),
    "OG": _spec(kind="global_oracle", retrieval="oracle"),
    "ORR": _spec(
        kind="global_oracle",
        retrieval="oracle_raw_dtw_raw_prior",
        distance_actions="raw",
        prior_actions="raw",
        expert_representation="raw",
        distance="dtw",
    ),
    "OCR": _spec(
        kind="global_oracle",
        retrieval="oracle_clipped_dtw_raw_prior",
        distance_actions="clipped",
        prior_actions="raw",
        expert_representation="clipped",
        distance="dtw",
    ),
    "ORC": _spec(
        kind="global_oracle",
        retrieval="oracle_raw_dtw_clipped_prior",
        distance_actions="raw",
        prior_actions="clipped",
        expert_representation="raw",
        distance="dtw",
    ),
    "OCC": _spec(
        kind="global_oracle",
        retrieval="oracle_clipped_dtw_clipped_prior",
        distance_actions="clipped",
        prior_actions="clipped",
        expert_representation="clipped",
        distance="dtw",
    ),
    "OL2C": _spec(
        kind="global_oracle",
        retrieval="oracle_clipped_l2_clipped_prior",
        distance_actions="clipped",
        prior_actions="clipped",
        expert_representation="clipped",
        distance="l2",
    ),
    "D50": _spec(kind="dual", retrieval="dual_50_50", visual_m=50, action_m=50, candidate_m=50),
    "A50": _spec(kind="dual", retrieval="action_50", visual_m=0, action_m=50, candidate_m=1),
    "U25": _spec(kind="dual", retrieval="dual_25_25", visual_m=25, action_m=25, candidate_m=25),
    "RD50": _spec(
        kind="dual",
        retrieval="union_direction",
        visual_m=50,
        action_m=50,
        selector="direction",
        memory_scale=0.5,
    ),
    "RA50": _spec(
        kind="dual",
        retrieval="action_direction",
        visual_m=0,
        action_m=50,
        selector="direction",
        memory_scale=0.5,
    ),
    "RL50": _spec(
        kind="dual",
        retrieval="union_l2",
        visual_m=50,
        action_m=50,
        selector="l2",
        memory_scale=0.5,
    ),
    "RV500": _spec(
        kind="dual",
        retrieval="visual500_l2",
        visual_m=500,
        action_m=0,
        selector="l2",
        memory_scale=0.5,
    ),
    "P": _spec(kind="probe", retrieval="intention_probe", prefix=0, exponent="none", memory_scale=0.0),
    "I1": _spec(kind="rerank", retrieval="direction", signal="direction", candidate_m=50),
    "I2": _spec(kind="rerank", retrieval="l2", signal="l2", candidate_m=50),
    "I3": _spec(kind="rerank", retrieval="cosine_l2", signal="cosine_l2", candidate_m=50),
    "I4": _spec(kind="rerank", retrieval="intent_blend", signal="l2", blend="softmax", candidate_m=50),
    "I5": _spec(
        kind="rerank",
        retrieval="intent_abstain",
        signal="l2",
        blend="softmax",
        abstain=True,
        candidate_m=50,
    ),
    "I4x": _spec(
        kind="rerank",
        retrieval="intent_xyz",
        signal="l2",
        blend="softmax",
        gripper="xyz",
        candidate_m=50,
    ),
}
for _scale_name, _scale in (("00", 0.0), ("25", 0.25), ("50", 0.5), ("75", 0.75), ("100", 1.0)):
    ARMS[f"S_R1_{_scale_name}"] = _spec(kind="top1", retrieval="top1", memory_scale=_scale)
    ARMS[f"S_R3_{_scale_name}"] = _spec(kind="top3", retrieval="uniform", top_k=3, memory_scale=_scale)
    ARMS[f"S_OG_{_scale_name}"] = _spec(kind="global_oracle", retrieval="oracle", memory_scale=_scale)
    ARMS[f"S_I1_{_scale_name}"] = _spec(
        kind="rerank",
        retrieval="direction",
        signal="direction",
        candidate_m=50,
        memory_scale=_scale,
    )
ARMS["RRR"] = _spec(
    kind="rerank",
    retrieval="raw_direction_raw_prior",
    signal="direction",
    candidate_m=50,
    memory_scale=0.5,
    intention_actions="raw",
    prior_actions="raw",
)
ARMS["RCR"] = _spec(
    kind="rerank",
    retrieval="clipped_direction_raw_prior",
    signal="direction",
    candidate_m=50,
    memory_scale=0.5,
    intention_actions="clipped",
    prior_actions="raw",
)
ARMS["RRC"] = _spec(
    kind="rerank",
    retrieval="raw_direction_clipped_prior",
    signal="direction",
    candidate_m=50,
    memory_scale=0.5,
    intention_actions="raw",
    prior_actions="clipped",
)
ARMS["RCC"] = _spec(
    kind="rerank",
    retrieval="clipped_direction_clipped_prior",
    signal="direction",
    candidate_m=50,
    memory_scale=0.5,
    intention_actions="clipped",
    prior_actions="clipped",
)
ARMS["SEL"] = _spec(
    kind="distilled",
    retrieval="oracle_distilled_top50",
    candidate_m=50,
    memory_scale=0.5,
)
ARMS["ASY"] = _spec(
    kind="asymmetric",
    retrieval="asymmetric_top1",
    memory_scale=0.5,
)
ARMS["RL2C"] = _spec(
    kind="rerank",
    retrieval="clipped_l2_clipped_prior",
    signal="l2",
    candidate_m=50,
    memory_scale=0.5,
    intention_actions="clipped",
    prior_actions="clipped",
)


def _arm_schedule(arm: dict, rate: float) -> str:
    """Task calibration schedule, or one fixed exponent when the arm sets it."""
    from robot_memory.broad_protocol import exponent_schedule

    return exponent_schedule(rate, arm.get("fixed_exponent"))


def _rerank_horizon(arm: dict) -> int:
    horizon = int(arm.get("rerank_horizon", arm["prefix"]))
    if horizon < 1:
        raise ValueError(f"rerank horizon must be positive, got {horizon}")
    return horizon


def _calibration(path: Path) -> dict | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    return {"stats": payload["stats"], "lambdas": payload["lambdas"]}


def _representation_chunks(bank, name: str):
    key = "action_chunk" if name == "raw" else "action_chunk_clipped"
    if key not in bank:
        raise KeyError(f"memory bank has no {key} representation")
    return bank[key]


def _make_steerer(arm, runtime, bank, module, task, allowed, rate, mean, std, calibration, episode_index):
    import torch

    policy = runtime["policy"]
    schedule = _arm_schedule(arm, rate)
    action_dim = int(policy.model.config.max_action_dim)
    dim_mask = _dimension_mask(arm, action_dim, torch)
    if arm["kind"] == "probe":
        return IntentionProbeSteerer(
            policy,
            runtime["env"],
            task,
            runtime["normalizer"],
            mean,
            std,
            full_denoise_replans=8 if episode_index < 4 else 0,
            noise_samples=4 if episode_index < 4 else 1,
        )
    if arm["kind"] == "global_oracle":
        distance_name = str(arm.get("distance_actions", "raw"))
        prior_name = str(arm.get("prior_actions", "raw"))
        distance_bank = _representation_chunks(bank, distance_name)
        prior_bank = None if prior_name == distance_name else _representation_chunks(bank, prior_name)
        return LiveOracleSteerer(
            policy,
            runtime["env"],
            distance_bank,
            list(bank["task_id"]),
            task,
            runtime["normalizer"],
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            action_mean=mean,
            action_std=std,
            mask_type=arm["mask"],
            record_plans=True,
            dim_mask=dim_mask,
            memory_scale=float(arm["memory_scale"]),
            prior_chunks=prior_bank,
            expert_representation=str(arm.get("expert_representation", "raw")),
            distance=str(arm.get("distance", "dtw")),
        )
    if arm["kind"] == "asymmetric":
        asymmetric = bank["asymmetric_module"]
        asymmetric_bank = bank["asymmetric_bank"]
        fuse = AsymmetricQueryEncoder(asymmetric)
        asymmetric_retriever = CosineRetriever(
            asymmetric_bank["z"],
            asymmetric_bank["action_chunk"],
            episode_ids=list(asymmetric_bank["episode_id"]),
            task_ids=list(asymmetric_bank["task_id"]),
            timesteps=[int(value) for value in asymmetric_bank["timestep"].tolist()],
            allowed_tasks=allowed,
            top_k=1,
            mode="top1",
        )
        return RetrievedActionSteerer(
            policy,
            asymmetric,
            "last_h",
            asymmetric_retriever,
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            representation="vlm_prefix_output",
            dim_mask=dim_mask,
            mask_type=arm["mask"],
            record_plans=True,
            memory_scale=float(arm["memory_scale"]),
            action_mean=mean,
            action_std=std,
            action_fuse=fuse,
        )
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=allowed,
        center_mean=module.center_mean,
        top_k=1,
        mode="top1",
    )
    if arm.get("n_eligible") is not None:
        retriever.n_eligible = int(arm["n_eligible"])
    if arm["kind"] == "dual":
        return DualPathOracleSteerer(
            policy,
            runtime["env"],
            bank["action_chunk"],
            list(bank["task_id"]),
            task,
            runtime["normalizer"],
            retriever,
            module,
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            distance=arm["distance"],
            memory_scale=float(arm["memory_scale"]),
            mask_type=arm["mask"],
            record_plans=True,
            dim_mask=dim_mask,
            action_mean=mean,
            action_std=std,
            visual_m=int(arm["visual_m"]),
            action_m=int(arm["action_m"]),
            selector=str(arm.get("selector") or "oracle"),
        )
    if arm["kind"] == "restricted":
        return RestrictedOracleSteerer(
            policy,
            runtime["env"],
            bank["action_chunk"],
            list(bank["task_id"]),
            task,
            runtime["normalizer"],
            retriever,
            module,
            beta=1.0,
            schedule=schedule,
            candidate_m=int(arm["candidate_m"]),
            steer_steps=int(arm["prefix"]),
            distance=arm["distance"],
            memory_scale=float(arm["memory_scale"]),
            mask_type=arm["mask"],
            record_plans=True,
            dim_mask=dim_mask,
        )
    if arm["kind"] == "top3":
        blended = BlendedRetriever(
            bank["z"],
            bank["action_chunk"],
            episode_ids=list(bank["episode_id"]),
            task_ids=list(bank["task_id"]),
            timesteps=[int(value) for value in bank["timestep"].tolist()],
            allowed_tasks=allowed,
            center_mean=module.center_mean,
            top_k=int(arm["top_k"]),
            mode="uniform",
            temperature=float(arm["temperature"]),
            prefix_steps=int(arm["prefix"]),
            gripper_mode=arm["gripper"],
            action_mean=mean,
            action_std=std,
        )
        return RetrievedActionSteerer(
            policy,
            module,
            "last_h",
            blended,
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            dim_mask=dim_mask,
            mask_type=arm["mask"],
            record_plans=True,
            memory_scale=float(arm["memory_scale"]),
            action_mean=mean,
            action_std=std,
        )
    if arm["kind"] == "distilled":
        reranker = DistilledReranker(
            retriever,
            bank["distilled_scorer"],
            mean,
            std,
            horizon=int(arm["prefix"]),
            candidate_m=int(arm["candidate_m"]),
        )
        return RetrievedActionSteerer(
            policy,
            module,
            "last_h",
            reranker,
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            dim_mask=dim_mask,
            mask_type=arm["mask"],
            record_plans=True,
            memory_scale=float(arm["memory_scale"]),
            action_mean=mean,
            action_std=std,
        )
    if arm["kind"] == "rerank":
        if calibration is None:
            raise SystemExit("intention reranking needs results/cross_task_intent_retrieval/offline_coverage/summary.json")
        intention_actions = str(arm.get("intention_actions", "raw"))
        prior_actions = str(arm.get("prior_actions", "raw"))
        reranker = IntentionReranker(
            retriever,
            signal=arm["signal"],
            stats=calibration["stats"],
            mean=mean,
            std=std,
            horizon=_rerank_horizon(arm),
            candidate_m=int(arm["candidate_m"]),
            blend=arm["blend"],
            abstain=bool(arm["abstain"]),
            lambdas=calibration["lambdas"] if arm["signal"] == "calibrated" else None,
            score_chunks=None if intention_actions == "raw" else _representation_chunks(bank, intention_actions),
            prior_chunks=None if prior_actions == "raw" else _representation_chunks(bank, prior_actions),
            clip_intention=intention_actions == "clipped",
            similarity_delta=arm.get("similarity_delta"),
            similarity_cap=int(arm.get("similarity_cap", 50)),
            n_eligible=arm.get("n_eligible"),
        )
        return RetrievedActionSteerer(
            policy,
            module,
            "last_h",
            reranker,
            beta=1.0,
            schedule=schedule,
            steer_steps=int(arm["prefix"]),
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            dim_mask=dim_mask,
            mask_type=arm["mask"],
            record_plans=True,
            memory_scale=float(arm["memory_scale"]),
            action_mean=mean,
            action_std=std,
        )
    return RetrievedActionSteerer(
        policy,
        module,
        "last_h",
        retriever,
        beta=1.0,
        schedule=schedule,
        steer_steps=int(arm["prefix"]),
        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
        dim_mask=dim_mask,
        mask_type=arm["mask"],
        record_plans=True,
        memory_scale=float(arm["memory_scale"]),
        action_mean=mean,
        action_std=std,
    )


def _load_distilled_models(bank, selector_checkpoint: Path | None = None) -> None:
    import torch

    root = results_dir() / "oracle_distilled_selector"
    selector_path = Path(selector_checkpoint) if selector_checkpoint else root / "selector" / "checkpoint.pt"
    if selector_checkpoint is not None and not selector_path.exists():
        raise SystemExit(f"missing selector checkpoint {selector_path}")
    if "distilled_scorer" not in bank and selector_path.exists():
        payload = torch.load(selector_path, map_location="cpu", weights_only=False)
        scorer = CandidateScorer(width=int(payload["width"]))
        scorer.load_state_dict(payload["state_dict"])
        scorer.eval()
        bank["distilled_scorer"] = scorer
    if "asymmetric_module" not in bank and (root / "asymmetric" / "checkpoint.pt").exists():
        payload = torch.load(root / "asymmetric" / "checkpoint.pt", map_location="cpu", weights_only=False)
        module = AsymmetricCompressor(
            query_steps=int(payload["query_steps"]),
            memory_steps=int(payload["memory_steps"]),
        )
        module.load_state_dict(payload["state_dict"])
        module.eval()
        bank["asymmetric_module"] = module
        bank["asymmetric_bank"] = load_bank(root / "asymmetric" / "bank.npz")


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=list(DIAGNOSTIC_TASKS))
    parser.add_argument("--arms", nargs="+", default=["R1", "O3", "O10", "O20", "O50"])
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--selector-checkpoint", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    import yaml

    unknown = [arm for arm in args.arms if arm not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}")
    config = yaml.safe_load(args.config.read_text())
    manifest_path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
    rates = {row["task"]: float(row["p_calibration"]) for row in json.loads(manifest_path.read_text())["tasks"]}
    bank_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    checkpoint = (
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt"
    )
    bank = load_bank(bank_path)
    if any(ARMS[arm].get("distance_actions") == "clipped" or ARMS[arm].get("prior_actions") == "clipped" for arm in args.arms):
        clipped_path = results_dir() / "clipped_action_memory" / "banks" / "shared_m50.npz"
        clipped = np.load(clipped_path, allow_pickle=False)
        clipped_ids = [str(value) for value in clipped["episode_id"].tolist()]
        if clipped_ids != [str(value) for value in bank["episode_id"]]:
            raise SystemExit(f"clipped bank episode order differs from {bank_path}")
        bank["action_chunk_clipped"] = torch.from_numpy(np.asarray(clipped["action_chunk_clipped"], dtype=np.float32))
    output = args.output or (results_dir() / "cross_task_intent_retrieval" / "online")
    output.mkdir(parents=True, exist_ok=True)
    arms_path = output / "arms.json"
    recorded = json.loads(arms_path.read_text()) if arms_path.exists() else {}
    recorded.update({arm: ARMS[arm] for arm in args.arms})
    arms_path.write_text(json.dumps(recorded, indent=2) + "\n")
    calibration = _calibration(results_dir() / "cross_task_intent_retrieval" / "offline_coverage" / "summary.json")
    needs_encoder = any(ARMS[arm]["kind"] not in {"probe", "global_oracle", "asymmetric"} for arm in args.arms)
    if any(ARMS[arm]["kind"] in {"distilled", "asymmetric"} for arm in args.arms):
        _load_distilled_models(bank, args.selector_checkpoint)
    for task in args.tasks:
        if task not in rates:
            raise SystemExit(f"steering manifest has no base rate for {task}")
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        from robot_memory.intent_retrieval import select_episode_slice

        online_ids = select_episode_slice(list(manifest["roles"]["online_eval"]), int(args.offset), int(args.limit))
        split_path = output / "episode_slice.json"
        recorded_split = json.loads(split_path.read_text()) if split_path.exists() else {}
        recorded_split[task] = online_ids
        split_path.write_text(json.dumps(recorded_split, indent=2) + "\n")
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != 50:
            raise SystemExit(f"expected a 50-step chunk, got {policy.config.chunk_size}")
        if int(policy.model.config.num_steps) != 10:
            raise SystemExit(f"expected 10 flow steps, got {policy.model.config.num_steps}")
        module = None
        if needs_encoder:
            module = _load_encoder(
                results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
                "last_h",
                args.device,
                checkpoint_path=checkpoint,
            )
        action_stats = action_norm_signature(runtime["normalizer"])
        mean = torch.tensor(action_stats["mean"][:4], dtype=torch.float32)
        std = torch.tensor(action_stats["std"][:4], dtype=torch.float32)
        allowed = sorted({str(value) for value in bank["task_id"] if str(value) != task})
        try:
            for arm_name in args.arms:
                arm = ARMS[arm_name]
                directory = output / arm_name / task
                directory.mkdir(parents=True, exist_ok=True)
                summary_path = directory / "episodes.jsonl"
                done = _done(summary_path)
                policy.config.n_action_steps = int(arm["replan"])
                for index, episode_id in enumerate(online_ids):
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    seed = int(record["seed"])
                    steerer = _make_steerer(
                        arm, runtime, bank, module, task, allowed, rates[task], mean, std, calibration, index
                    )
                    steerer.install()
                    trace: list = []
                    try:
                        episode = _rollout(
                            runtime,
                            seed,
                            seed,
                            None,
                            expected_fingerprint=str(record["config_fingerprint"]),
                            fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version", 2)),
                            task=task,
                            motion_trace=trace,
                        )
                    finally:
                        plans = list(getattr(steerer, "plan_log", []))
                        steerer.uninstall()
                    stored = dict(arm)
                    stored["exponent"] = "base" if arm["kind"] != "probe" else "none"
                    _store_episode(
                        directory,
                        summary_path,
                        arm_name,
                        stored,
                        task,
                        episode_id,
                        seed,
                        episode,
                        trace,
                        plans,
                        mean.numpy(),
                        std.numpy(),
                        rates[task],
                    )
                    print(
                        f"{arm_name} {task} {episode_id} success={episode['success']} steps={episode['n_steps']} "
                        f"exponent={steering_exponent(rates[task]):.3f}",
                        flush=True,
                    )
        finally:
            runtime["env"].close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
