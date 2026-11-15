#!/usr/bin/env python3
"""Raw-prefix retrieval on Xing's shared 50 x 35 bank, with his exponents.

Tasks, bank episodes, rollout seeds, and the exponent rule are taken from
scripts/eval_shared_memory.py unchanged. The bank is the first 50 stored
episodes of each of the 35 evaluation tasks, with no task filter.

At every replanning step both keys are computed from the same observation:
the compressor's 64-D output and the L2-normalized 960-D pooled prefix (the
compressor's input). Both banks hold the same rows, so each key picks one row.
The exponent always comes from the compressor's top-1 cosine through
steering_exponent(p_calibration, cosine), exactly as in Xing's run, so the two
arms share the exponent rule and differ only in which chunk steers. ``--arm``
chooses which pick steers. Both picks are logged on every query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean, _subset_bank  # noqa: E402
from eval_shared_memory import EPISODES_PER_TASK, _shared_bank, _target_tasks  # noqa: E402

OUTPUT = {"raw": "shared_memory_m50_raw", "compressed": "shared_memory_m50_compressed_rerun"}


def _shared_raw_bank(benchmark: Path, reference: dict) -> dict:
    """The raw-key bank with exactly the rows of Xing's shared bank, in the same order."""
    import torch

    parts_z = []
    episode_ids: list[str] = []
    for task in EVAL_TASKS:
        selected = json.loads((benchmark / "banks" / task / "selected_episodes.json").read_text())
        subset = _subset_bank(load_bank(benchmark / "banks_raw" / task / "m300.npz"), selected[:EPISODES_PER_TASK])
        parts_z.append(subset["z"])
        episode_ids.extend(subset["episode_id"])
    z = torch.cat(parts_z, dim=0)
    if episode_ids != list(reference["episode_id"]):
        raise SystemExit("raw shared bank rows differ from the compressed shared bank")
    raw = dict(reference)
    raw["z"] = torch.nn.functional.normalize(z.float(), dim=-1)
    return raw


class _Tap:
    """Wraps the compressor and keeps its last input, the pooled 960-D prefix."""

    def __init__(self, module) -> None:
        self.module = module
        self.last_input = None
        for name in ("transform_net", "center_mean", "feature_representation"):
            setattr(self, name, getattr(module, name, None))

    def __call__(self, features):
        self.last_input = features.detach()
        return self.module(features)

    def __getattr__(self, name):
        return getattr(self.module, name)


class _DualRetriever:
    """Top-1 from both keys. Steers with ``arm``. Reports ``score_key``'s cosine for the exponent."""

    def __init__(self, compressed, raw, tap: _Tap, arm: str, score_key: str = "compressed") -> None:
        self.compressed = compressed
        self.raw = raw
        self.tap = tap
        self.arm = arm
        self.score_key = score_key
        self.center_mean = None
        self.last_embedding = None
        self.last_diagnostics = None

    def retrieve(self, embedding):
        import torch

        comp_prior = self.compressed.retrieve(embedding)
        comp = self.compressed.last_diagnostics
        raw_query = torch.nn.functional.normalize(self.tap.last_input.float().reshape(1, -1), dim=-1)
        raw_prior = self.raw.retrieve(raw_query[0])
        raw = self.raw.last_diagnostics
        steer = raw if self.arm == "raw" else comp
        self.last_embedding = (self.raw if self.arm == "raw" else self.compressed).last_embedding
        diagnostics = dict(steer)
        diagnostics["scores"] = list((raw if self.score_key == "raw" else comp)["scores"])
        diagnostics["steer_arm"] = self.arm
        diagnostics["compressed_pick"] = _pick(comp)
        diagnostics["raw_pick"] = _pick(raw)
        self.last_diagnostics = diagnostics
        return raw_prior if self.arm == "raw" else comp_prior


def _pick(diagnostics: dict) -> dict:
    return {
        "index": diagnostics["indices"][0],
        "episode_id": diagnostics["episode_ids"][0],
        "task": diagnostics["source_tasks"][0],
        "timestep": diagnostics["timesteps"][0],
        "cosine": diagnostics["scores"][0],
    }


def _expected_steps(benchmark: Path, task: str) -> float:
    path = benchmark / "shared_memory_m50" / f"{task}.jsonl"
    return float(sum(int(row["n_steps"]) for row in read_jsonl(path))) if path.exists() else 50000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(OUTPUT), default="raw")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    benchmark = results_dir() / "general_task_benchmark"
    grouped = _target_tasks(json.loads((benchmark / "summary.json").read_text()))
    if args.tasks:
        grouped = [item for item in grouped if item[1]["task"] in set(args.tasks)]
    loads = [0.0] * args.workers
    shards: list[list] = [[] for _ in range(args.workers)]
    for item in sorted(grouped, key=lambda item: -_expected_steps(benchmark, item[1]["task"])):
        index = loads.index(min(loads))
        shards[index].append(item)
        loads[index] += _expected_steps(benchmark, item[1]["task"])
    mine = shards[args.worker]
    root = benchmark / OUTPUT[args.arm]
    root.mkdir(parents=True, exist_ok=True)
    comp_bank = _shared_bank(benchmark)
    raw_bank = _shared_raw_bank(benchmark, comp_bank)
    print(f"worker {args.worker}/{args.workers} arm={args.arm}: {[row['task'] for _g, row in mine]}", flush=True)
    module = _load_encoder(
        benchmark / "compressor", "last_h", args.device, checkpoint_path=benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    )
    tap = _Tap(module)
    for group, task_row in mine:
        task = str(task_row["task"])
        rate = float(task_row["p_calibration"])
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[: args.limit]
        version = fingerprint_version_for(task)
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)

        def exponent_for(cosine: float, success_rate: float = rate) -> float:
            return steering_exponent(success_rate, cosine)

        log_path = root / f"{task}.jsonl"
        try:
            done = {str(row["episode_id"]) for row in read_jsonl(log_path)} if log_path.exists() else set()
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                kwargs = dict(retrieval_k=1, retrieval_mode="top1", retrieval_temperature=1.0, allowed_tasks=None, center=False)
                retriever = _DualRetriever(
                    _bank_retriever(comp_bank, center_mean=getattr(module, "center_mean", None), **kwargs),
                    _bank_retriever(raw_bank, center_mean=None, **kwargs),
                    tap,
                    args.arm,
                )
                steerer = RetrievedActionSteerer(
                    runtime["policy"],
                    tap,
                    "last_h",
                    retriever,
                    beta=1.0,
                    schedule="pow:0.15000000",
                    transform=getattr(module, "transform_net", None),
                    action_mean=action_mean,
                    action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    schedule_from_cosine=exponent_for,
                )
                steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        seed,
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=version,
                        task=task,
                    )
                finally:
                    steerer.uninstall()
                log = steerer.retrieval_log
                if not log:
                    raise SystemExit(f"{task} {episode_id} recorded no retrievals")
                steer_key = "raw_pick" if args.arm == "raw" else "compressed_pick"
                episode.update(
                    {
                        "episode_id": episode_id,
                        "noise_seed": seed,
                        "config_fingerprint": str(record["config_fingerprint"]),
                        "p_calibration": rate,
                        "group": group,
                        "arm": args.arm,
                        "mean_cosine": _mean([float(row["retrieval_cosine"]) for row in log]),
                        "mean_exponent": _mean([float(row["gamma_exponent"]) for row in log]),
                        "fraction_same_task": _mean([float(row[steer_key]["task"] == task) for row in log]),
                        "fraction_same_task_raw": _mean([float(row["raw_pick"]["task"] == task) for row in log]),
                        "fraction_same_task_compressed": _mean([float(row["compressed_pick"]["task"] == task) for row in log]),
                        "fraction_same_row": _mean([float(row["raw_pick"]["index"] == row["compressed_pick"]["index"]) for row in log]),
                        "fraction_same_episode": _mean(
                            [float(row["raw_pick"]["episode_id"] == row["compressed_pick"]["episode_id"]) for row in log]
                        ),
                        "picks": [
                            {"raw": row["raw_pick"], "compressed": row["compressed_pick"], "exponent": row["gamma_exponent"]}
                            for row in log
                        ],
                        "n_steered_chunks": steerer.n_chunks,
                    }
                )
                episode.pop("retrieval", None)
                append_unique_jsonl(log_path, episode, "episode_id")
                print(
                    f"{args.arm} {group} {task} {episode_id}: success={episode['success']} steps={episode['n_steps']} "
                    f"same_task raw={episode['fraction_same_task_raw']:.2f} comp={episode['fraction_same_task_compressed']:.2f} "
                    f"agree={episode['fraction_same_row']:.2f} exponent={episode['mean_exponent']:.3f}",
                    flush=True,
                )
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    print("SHARED_MEMORY_RAW_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
