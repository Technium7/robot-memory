#!/usr/bin/env python3
"""Train Last-KV or All-KV on compressor_train and select with compressor_val.

retrieval_test, memory_pool, and online_eval are not loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _split(
    dataset: Path,
    manifest: dict,
    role: str,
    allowed: tuple[str, ...],
    feature_dirname: str = "features",
    action_horizon: int | None = None,
):
    from robot_memory.features import load_windows

    return load_windows(
        dataset,
        manifest,
        role,
        allowed=allowed,
        feature_dirname=feature_dirname,
        action_horizon=action_horizon,
    )


def select_temperatures(train, val, config, layer_dim: int, n_layers: int) -> dict:
    from robot_memory.compressors import build_compressor
    from robot_memory.train_loop import TrainConfig, median_dtw, train_compressor

    tau_a = median_dtw(train.actions, sample=min(128, train.actions.shape[0]), seed=config.seed)
    scores = {}
    best_tau = None
    best_score = float("inf")
    for tau_z in config.tau_z_grid:
        total = 0.0
        for encoder in ("last_kv", "all_kv"):
            module = build_compressor(
                encoder, n_layers=n_layers, layer_dim=layer_dim, embedding_dim=config.embedding_dim
            )
            result = train_compressor(
                module,
                encoder,
                train,
                val,
                TrainConfig(
                    batch_size=config.batch_size,
                    learning_rate=config.learning_rate,
                    weight_decay=config.weight_decay,
                    max_epochs=config.sweep_epochs,
                    early_stopping_patience=config.sweep_epochs,
                    embedding_dim=config.embedding_dim,
                    seed=config.seed,
                    tau_a=tau_a,
                    tau_z=float(tau_z),
                    min_timestep_gap=config.action_horizon,
                    device=config.device,
                ),
            )
            total += float(result["best_val_mean_dtw"])
        mean_score = total / 2.0
        scores[str(tau_z)] = mean_score
        print(f"temperature sweep tau_z={tau_z} mean val DTW={mean_score:.4f}")
        if mean_score < best_score:
            best_score = mean_score
            best_tau = float(tau_z)
    return {"tau_a": tau_a, "tau_z": best_tau, "sweep": scores, "selection_role": "compressor_val"}


def train_one(
    encoder: str,
    train,
    val,
    config,
    temperatures: dict,
    layer_dim: int,
    n_layers: int,
    output: Path,
    manifest_hash: str,
    *,
    distance_fn=None,
    checkpoint_name: str | None = None,
    objective: str = "action_dtw",
) -> None:
    import torch

    from robot_memory.compressors import build_compressor
    from robot_memory.manifest import file_sha256
    from robot_memory.train_loop import TrainConfig, train_compressor

    module = build_compressor(encoder, n_layers=n_layers, layer_dim=layer_dim, embedding_dim=config.embedding_dim)
    result = train_compressor(
        module,
        encoder,
        train,
        val,
        TrainConfig(
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            early_stopping_patience=config.early_stopping_patience,
            embedding_dim=config.embedding_dim,
            seed=config.seed,
            tau_a=float(temperatures["tau_a"]),
            tau_z=float(temperatures["tau_z"]),
            min_timestep_gap=config.action_horizon,
            device=config.device,
            distance_fn=distance_fn,
            transform_module=getattr(config, "transform_module", None),
            action_mean=getattr(config, "action_mean", None),
            action_std=getattr(config, "action_std", None),
            loss_name=getattr(config, "loss_name", "soft"),
            cross_episode=bool(getattr(config, "cross_episode", False)),
        ),
    )
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights = module.layer_weights()
    layer_weights = None if weights is None else [float(value) for value in weights.detach().cpu().tolist()]
    payload = {
        "encoder": encoder,
        "state_dict": result["state_dict"],
        "layer_dim": layer_dim,
        "n_layers": n_layers,
        "embedding_dim": config.embedding_dim,
        "best_epoch": result["best_epoch"],
        "best_val_mean_dtw": result["best_val_mean_dtw"],
        "tau_a": result["tau_a"],
        "tau_z": result["tau_z"],
        "seed": result["seed"],
        "objective": objective,
        "transform_state_dict": result.get("transform_state_dict"),
        "layer_weights": layer_weights,
        "manifest_sha256": manifest_hash,
        "roles_used_for_updates": ["compressor_train"],
        "roles_used_for_selection": ["compressor_val"],
        "history": result["history"],
    }
    path = checkpoint_dir / f"{checkpoint_name or encoder}.pt"
    torch.save(payload, path)
    meta = {
        key: value
        for key, value in payload.items()
        if key not in {"state_dict", "history", "transform_state_dict"}
    }
    meta["has_transform"] = result.get("transform_state_dict") is not None
    meta["sha256"] = file_sha256(path)
    meta["n_parameters"] = sum(parameter.numel() for parameter in module.parameters())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    log_dir = output / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{checkpoint_name or encoder}.jsonl").open("w") as handle:
        for row in result["history"]:
            handle.write(json.dumps(row) + "\n")
    print(
        f"{encoder} best epoch {result['best_epoch']} "
        f"val DTW {result['best_val_mean_dtw']:.4f} sha256 {meta['sha256'][:12]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--encoder", choices=("last_kv", "all_kv", "both", "last_h"), default="both")
    parser.add_argument("--feature-dir", default="features")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--sweep-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tau-z", type=float, default=None)
    parser.add_argument("--tau-a", type=float, default=None)
    parser.add_argument("--reselect-temperature", action="store_true")
    parser.add_argument(
        "--invariant",
        action="store_true",
        help="Train Last-KV with scale/rotation-invariant action DTW targets.",
    )
    parser.add_argument(
        "--loss",
        choices=("soft", "infonce"),
        default="soft",
        help="soft is the DTW mixture. infonce keeps only the nearest action as the positive.",
    )
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument(
        "--cross-episode",
        action="store_true",
        help="Drop same-episode pairs from the soft DTW loss. Independent of --action-horizon.",
    )
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    from robot_memory.manifest import load_manifest, manifest_sha256
    from robot_memory.paths import data_dir

    dataset = args.dataset or (data_dir() / "kv_push_wall")
    output = args.output or (results_dir() / "kv_compression")
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(dataset / "manifest.json")
    if args.cross_episode and args.action_horizon is not None:
        raise SystemExit("run --action-horizon and --cross-episode as separate trainings")
    if args.action_horizon is not None and args.action_horizon < 1:
        raise SystemExit(f"--action-horizon must be positive, got {args.action_horizon}")
    train = _split(
        dataset, manifest, "compressor_train", ("compressor_train",), args.feature_dir, args.action_horizon
    )
    val = _split(
        dataset, manifest, "compressor_val", ("compressor_val",), args.feature_dir, args.action_horizon
    )
    if args.encoder == "last_h":
        if train.features.shape[1] != 1:
            raise SystemExit(f"last-H features must be (n, 1, dim), got {tuple(train.features.shape)}")
        layer_dim = int(train.features.shape[2])
        n_layers = 1
    elif train.features.shape[1] != 16 or train.features.shape[2] != 640:
        raise SystemExit(f"expected pooled KV (16, 640), got {tuple(train.features.shape[1:])}")
    else:
        layer_dim = 640
        n_layers = 16
    namespace = argparse.Namespace(
        batch_size=args.batch_size or int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        max_epochs=args.max_epochs or int(config["max_epochs"]),
        early_stopping_patience=int(config["early_stopping_patience"]),
        embedding_dim=int(config["embedding_dim"]),
        seed=int(config["seed"]),
        action_horizon=args.action_horizon or int(config["action_horizon"]),
        cross_episode=bool(args.cross_episode),
        device=args.device or config["device"],
        sweep_epochs=args.sweep_epochs or int(config["sweep_epochs"]),
        tau_z_grid=tuple(float(value) for value in config["tau_z_grid"]),
        loss_name=args.loss,
    )
    temperature_path = output / "temperatures.json"
    if args.tau_z is not None and args.tau_a is not None:
        temperatures = {"tau_a": args.tau_a, "tau_z": args.tau_z, "sweep": {}, "selection_role": "compressor_val"}
    elif temperature_path.exists() and not args.reselect_temperature:
        temperatures = json.loads(temperature_path.read_text())
    else:
        temperatures = select_temperatures(train, val, namespace, 640, 16)
        temperature_path.write_text(json.dumps(temperatures, indent=2) + "\n")
    encoders = ("last_kv", "all_kv") if args.encoder == "both" else (args.encoder,)
    manifest_hash = manifest_sha256(dataset / "manifest.json")
    distance_fn = None
    objective = "action_dtw"
    checkpoint_name = None
    if args.invariant:
        if encoders != ("last_kv",):
            raise SystemExit("--invariant trains last_kv only")
        import torch

        from robot_memory.action_invariant import ActionTransformNet, invariant_alignment

        index = json.loads((dataset / "features" / "index.json").read_text())
        signature = index["action_norm"]
        mean = torch.tensor(signature["mean"], dtype=torch.float32, device=namespace.device)
        std = torch.tensor(signature["std"], dtype=torch.float32, device=namespace.device)
        namespace.action_mean = mean
        namespace.action_std = std
        namespace.transform_module = ActionTransformNet(int(namespace.embedding_dim))

        def distance_fn(actions):
            raw = actions * std + mean
            distances, scale, theta = invariant_alignment(raw)
            distances = distances.masked_fill(
                torch.eye(distances.shape[0], dtype=torch.bool, device=distances.device), 0.0
            )
            return distances, scale.detach(), theta.detach()

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(namespace.seed))
        take = min(128, train.actions.shape[0])
        choice = torch.randperm(train.actions.shape[0], generator=generator)[:take]
        sample = distance_fn(train.actions[choice].to(namespace.device))[0]
        eye = torch.eye(take, dtype=torch.bool, device=sample.device)
        tau_a = float(sample[~eye].median().item())
        temperatures = dict(temperatures)
        temperatures["tau_a"] = tau_a
        temperatures["invariant"] = {
            "scales": [0.5, 0.75, 1.0, 1.5, 2.0],
            "angles": 8,
            "action_space": "unnormalized_xyz_plus_gripper",
        }
        (output / "temperatures_invariant.json").write_text(json.dumps(temperatures, indent=2) + "\n")
        print(f"invariant tau_A={tau_a:.4f} tau_Z={temperatures['tau_z']}")
        objective = "invariant_action_dtw_with_transform"
        checkpoint_name = "last_kv_invariant"
    if args.loss == "infonce":
        if args.invariant:
            raise SystemExit("--loss infonce does not combine with the invariant transform")
        objective = "single_positive_infonce"
    elif args.cross_episode:
        objective = "action_dtw_cross_episode"
    elif args.action_horizon is not None:
        objective = f"action_dtw_horizon_{args.action_horizon}"
        from robot_memory.train_loop import median_dtw

        temperatures = dict(temperatures)
        temperatures["tau_a"] = median_dtw(
            train.actions, sample=min(128, train.actions.shape[0]), seed=int(namespace.seed)
        )
        print(f"horizon {args.action_horizon} tau_A={temperatures['tau_a']:.4f} tau_Z={temperatures['tau_z']}")
    for encoder in encoders:
        this_name = checkpoint_name
        if args.loss == "infonce" and this_name is None:
            this_name = f"{encoder}_infonce"
        elif args.cross_episode and this_name is None:
            this_name = f"{encoder}_crossepi"
        elif args.action_horizon is not None and this_name is None:
            this_name = f"{encoder}_h{args.action_horizon}"
        train_one(
            encoder,
            train,
            val,
            namespace,
            temperatures,
            layer_dim,
            n_layers,
            output,
            manifest_hash,
            distance_fn=distance_fn,
            checkpoint_name=this_name,
            objective=objective,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
