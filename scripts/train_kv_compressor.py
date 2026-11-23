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


def _feature_representation(dataset_paths: list[Path], feature_dir: str) -> str | None:
    recorded = []
    for path in dataset_paths:
        index = path / feature_dir / "index.json"
        if not index.exists():
            continue
        value = json.loads(index.read_text()).get("representation")
        if value:
            recorded.append(str(value))
    unique = sorted(set(recorded))
    if len(unique) > 1:
        raise SystemExit(f"feature directories record different representations: {unique}")
    return unique[0] if unique else None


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
    extra_meta: dict | None = None,
) -> None:
    import torch

    from robot_memory.compressors import build_compressor
    from robot_memory.manifest import file_sha256
    from robot_memory.train_loop import TrainConfig, train_compressor

    module = build_compressor(
        encoder,
        n_layers=n_layers,
        layer_dim=layer_dim,
        embedding_dim=config.embedding_dim,
        mlp_hidden_layers=int(getattr(config, "mlp_hidden_layers", 1)),
    )
    # Written after every epoch; --resume continues from it.
    resume_state_path = output / "checkpoints" / f"{checkpoint_name or encoder}.resume.pt"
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
            balance_tasks=bool(getattr(config, "balance_tasks", False)),
            hierarchical_batches=bool(getattr(config, "hierarchical_batches", False)),
            tasks_per_batch=int(getattr(config, "tasks_per_batch", 4)),
            windows_per_task=int(getattr(config, "windows_per_task", 16)),
            same_task_loss=bool(getattr(config, "same_task_loss", False)),
            per_task_validation=bool(getattr(config, "per_task_validation", False)),
            validation_queries=int(getattr(config, "validation_queries", 32)),
            validation_references=int(getattr(config, "validation_references", 128)),
            min_epochs=int(getattr(config, "min_epochs", 0)),
            selection_window=int(getattr(config, "selection_window", 1)),
            correction_mode=getattr(config, "correction_mode", None),
            center_embeddings=bool(getattr(config, "center_embeddings", False)),
            ema_centered=bool(getattr(config, "ema_centered", False)),
            ema_momentum=float(getattr(config, "ema_momentum", 0.99)),
            resume_state_path=str(resume_state_path),
            resume=bool(getattr(config, "resume", False)),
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
        "center_mean": result.get("center_mean"),
        "ema_centered": bool(result.get("ema_centered", False)),
        "ema_momentum": result.get("ema_momentum"),
        "ema_mean": result.get("ema_mean"),
        "mlp_hidden_layers": int(getattr(config, "mlp_hidden_layers", 1)),
        "objective": objective,
        "transform_state_dict": result.get("transform_state_dict"),
        "layer_weights": layer_weights,
        "manifest_sha256": manifest_hash,
        "roles_used_for_updates": ["compressor_train"],
        "roles_used_for_selection": ["compressor_val"],
        "history": result["history"],
    }
    if extra_meta:
        payload.update(extra_meta)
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
    parser.add_argument("--datasets", type=Path, nargs="*", default=None)
    parser.add_argument("--checkpoint-name", default=None)
    parser.add_argument(
        "--balance-tasks",
        action="store_true",
        help="Draw an equal number of windows from each task in every batch.",
    )
    parser.add_argument(
        "--hierarchical-batches",
        action="store_true",
        help="Each batch draws 4 tasks and 16 windows from each, rotating across the epoch.",
    )
    parser.add_argument("--tasks-per-batch", type=int, default=4)
    parser.add_argument("--windows-per-task", type=int, default=16)
    parser.add_argument(
        "--validation-queries",
        type=int,
        default=32,
        help="Per-task cap on validation queries. Used with hierarchical batches.",
    )
    parser.add_argument("--validation-references", type=int, default=128)
    parser.add_argument("--patience", type=int, default=None, help="Early-stopping patience (default: config).")
    parser.add_argument("--min-epochs", type=int, default=0, help="Do not stop early before this many epochs.")
    parser.add_argument("--selection-window", type=int, default=1,
                        help="Pick the checkpoint by the mean validation score of the last N epochs.")
    parser.add_argument(
        "--within-task-temperature",
        action="store_true",
        help="Set tau_A from within-task training DTW and keep the established tau_Z.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--encoder", choices=("last_kv", "all_kv", "both", "last_h"), default="both")
    parser.add_argument("--feature-dir", default="features")
    parser.add_argument(
        "--mlp-hidden-layers",
        type=int,
        choices=(1, 2),
        default=1,
        help="Default is Linear-GELU-Linear. 2 adds Linear(256, 256) and another GELU.",
    )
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
        "--path-invariant",
        action="store_true",
        help="Train Last-H with yaw-invariant DTW over relative XYZ paths and gripper cost.",
    )
    parser.add_argument(
        "--path-invariant-scale",
        action="store_true",
        help="Also search positive path scales; disabled by default because action magnitude is meaningful.",
    )
    parser.add_argument(
        "--path-gripper-weight",
        type=float,
        default=1.0,
        help="Squared-cost weight of the unchanged gripper channel in --path-invariant.",
    )
    parser.add_argument(
        "--path-no-transform",
        action="store_true",
        help="Use the path-invariant DTW for retrieval only: no rotation head, so steering uses the memory as stored "
        "and the checkpoint is selected on plain validation DTW.",
    )
    parser.add_argument(
        "--cmass-invariant",
        action="store_true",
        help="Train Last-H with cMass Angle/Arc-Length features and DTW (Vlachos et al., KDD 2004).",
    )
    parser.add_argument(
        "--cmass-gripper-weight",
        type=float,
        default=1.0,
        help="Squared-cost gripper-command weight in --cmass-invariant; set zero for the paper's trajectory-only descriptor.",
    )
    parser.add_argument(
        "--cmass-z-weight",
        type=float,
        default=1.0,
        help="Squared-cost vertical-delta weight in --cmass-invariant.",
    )
    parser.add_argument(
        "--cmass-keep-scale",
        action="store_true",
        help="Keep absolute XY/Z magnitudes in --cmass-invariant instead of normalizing by total XY arc length.",
    )
    parser.add_argument(
        "--loss",
        choices=("soft", "infonce"),
        default="soft",
        help="soft is the DTW mixture. infonce keeps only the nearest action as the positive.",
    )
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument(
        "--command-correction",
        choices=("rigid", "similarity"),
        default=None,
        help="Also learn an xyz command correction and z rotation. similarity adds a scale.",
    )
    parser.add_argument(
        "--cross-episode",
        action="store_true",
        help="Drop same-episode pairs from the soft DTW loss. Independent of --action-horizon.",
    )
    parser.add_argument(
        "--center-embeddings",
        action="store_true",
        help="Subtract each batch mean and L2-normalize again before the loss and the command head.",
    )
    parser.add_argument(
        "--ema-centered",
        action="store_true",
        help="Train on embeddings centered by a stopped EMA mean. The original loss stays the default.",
    )
    parser.add_argument(
        "--ema-momentum",
        type=float,
        default=0.99,
        help="Momentum m in mu <- m * mu + (1 - m) * batch mean. Used with --ema-centered.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from checkpoints/<name>.resume.pt, written after every epoch. Raise --max-epochs to extend a finished run.",
    )
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    from robot_memory.manifest import load_manifest, manifest_sha256
    from robot_memory.multitask import assert_disjoint_episode_ids, concat_splits
    from robot_memory.tasks import dataset_dir_for

    if args.datasets:
        dataset_paths = list(args.datasets)
    else:
        config_task = config["task"]
        if isinstance(config_task, list):
            raise SystemExit("a multi-task config needs --dataset or --datasets")
        dataset_paths = [args.dataset or dataset_dir_for(str(config_task))]
    output = args.output or (results_dir() / "kv_compression")
    output.mkdir(parents=True, exist_ok=True)
    manifests = [load_manifest(path / "manifest.json") for path in dataset_paths]
    if len(manifests) > 1:
        assert_disjoint_episode_ids(manifests)
    manifest = manifests[0]
    dataset = dataset_paths[0]
    if args.cross_episode and args.action_horizon is not None:
        raise SystemExit("run --action-horizon and --cross-episode as separate trainings")
    if args.action_horizon is not None and args.action_horizon < 1:
        raise SystemExit(f"--action-horizon must be positive, got {args.action_horizon}")
    train_parts = [
        _split(path, item, "compressor_train", ("compressor_train",), args.feature_dir, args.action_horizon)
        for path, item in zip(dataset_paths, manifests, strict=True)
    ]
    val_parts = [
        _split(path, item, "compressor_val", ("compressor_val",), args.feature_dir, args.action_horizon)
        for path, item in zip(dataset_paths, manifests, strict=True)
    ]
    train = train_parts[0] if len(train_parts) == 1 else concat_splits(train_parts)
    val = val_parts[0] if len(val_parts) == 1 else concat_splits(val_parts)
    if len(dataset_paths) > 1 and not args.balance_tasks:
        args.balance_tasks = True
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
        early_stopping_patience=int(args.patience) if args.patience is not None else int(config["early_stopping_patience"]),
        min_epochs=int(args.min_epochs),
        selection_window=int(args.selection_window),
        embedding_dim=int(config["embedding_dim"]),
        seed=int(config["seed"]),
        action_horizon=args.action_horizon or int(config["action_horizon"]),
        cross_episode=bool(args.cross_episode),
        balance_tasks=bool(args.balance_tasks),
        hierarchical_batches=bool(args.hierarchical_batches),
        tasks_per_batch=int(args.tasks_per_batch),
        windows_per_task=int(args.windows_per_task),
        same_task_loss=bool(args.hierarchical_batches),
        per_task_validation=bool(args.hierarchical_batches),
        validation_queries=int(args.validation_queries),
        validation_references=int(args.validation_references),
        device=args.device or config["device"],
        sweep_epochs=args.sweep_epochs or int(config["sweep_epochs"]),
        tau_z_grid=tuple(float(value) for value in config["tau_z_grid"]),
        loss_name=args.loss,
        center_embeddings=bool(args.center_embeddings),
        ema_centered=bool(args.ema_centered),
        ema_momentum=float(args.ema_momentum),
        mlp_hidden_layers=int(args.mlp_hidden_layers),
        resume=bool(args.resume),
    )
    temperature_path = output / "temperatures.json"
    if args.hierarchical_batches:
        width = int(args.tasks_per_batch) * int(args.windows_per_task)
        if width != int(namespace.batch_size):
            raise SystemExit(
                f"hierarchical batches are {args.tasks_per_batch} x {args.windows_per_task} = {width}, "
                f"not batch size {namespace.batch_size}"
            )
        if not train.tasks:
            raise SystemExit("hierarchical batches require a task label on every window")
    if args.tau_z is not None and args.tau_a is not None:
        temperatures = {"tau_a": args.tau_a, "tau_z": args.tau_z, "sweep": {}, "selection_role": "compressor_val"}
    elif args.within_task_temperature:
        if not train.tasks:
            raise SystemExit("--within-task-temperature requires task labels")
        if temperature_path.exists() and not args.reselect_temperature:
            temperatures = json.loads(temperature_path.read_text())
            if temperatures.get("experiment") != "general_task_benchmark" or temperatures.get("tau_a_source") != "within_task_median":
                raise SystemExit(
                    f"{temperature_path} is not a within-task temperature file for this experiment. "
                    "Use a fresh output directory."
                )
        else:
            from robot_memory.train_loop import within_task_median_dtw

            tau_a, per_task_tau = within_task_median_dtw(
                train.actions,
                list(train.tasks),
                sample_per_task=min(128, train.actions.shape[0]),
                seed=int(namespace.seed),
            )
            tau_z = 0.2 if args.tau_z is None else float(args.tau_z)
            temperatures = {
                "tau_a": tau_a,
                "tau_z": tau_z,
                "sweep": {},
                "selection_role": "compressor_val",
                "tau_a_source": "within_task_median",
                "tau_z_source": "established_last_h_default" if args.tau_z is None else "cli",
                "experiment": "general_task_benchmark",
                "per_task_median_dtw": per_task_tau,
            }
            temperature_path.write_text(json.dumps(temperatures, indent=2) + "\n")
            print(f"within-task tau_A={tau_a:.4f} tau_Z={tau_z:.4f}")
    elif temperature_path.exists() and not args.reselect_temperature:
        temperatures = json.loads(temperature_path.read_text())
    elif args.encoder == "last_h":
        from robot_memory.train_loop import median_dtw

        # The established soft-DTW run selected tau_z = 0.2. Last-H keeps that
        # temperature. tau_A is the median training DTW on this split only.
        tau_a = (
            float(args.tau_a)
            if args.tau_a is not None
            else median_dtw(train.actions, sample=min(128, train.actions.shape[0]), seed=int(namespace.seed))
        )
        tau_z = 0.2 if args.tau_z is None else float(args.tau_z)
        temperatures = {
            "tau_a": tau_a,
            "tau_z": tau_z,
            "sweep": {},
            "selection_role": "compressor_val",
            "tau_z_source": "established_last_h_default" if args.tau_z is None else "cli",
        }
        temperature_path.write_text(json.dumps(temperatures, indent=2) + "\n")
        print(f"last_h tau_A={tau_a:.4f} tau_Z={tau_z:.4f}")
    else:
        temperatures = select_temperatures(train, val, namespace, 640, 16)
        temperature_path.write_text(json.dumps(temperatures, indent=2) + "\n")
    encoders = ("last_kv", "all_kv") if args.encoder == "both" else (args.encoder,)
    manifest_hashes = {
        str(item.get("task")): manifest_sha256(path / "manifest.json")
        for path, item in zip(dataset_paths, manifests, strict=True)
    }
    manifest_hash = manifest_hashes[str(manifest.get("task"))] if len(manifest_hashes) == 1 else json.dumps(manifest_hashes, sort_keys=True)
    from robot_memory.features import fit_standardizer, save_standardizer

    task_names = sorted({task for task in (train.tasks or []) })
    standardizer_path = output / "train_standardizer.npz"
    save_standardizer(
        standardizer_path,
        fit_standardizer(train.features),
        source_role="compressor_train",
        tasks=task_names or None,
    )
    from robot_memory.manifest import file_sha256

    train_counts: dict[str, int] = {}
    for _episode_id, task_name in zip(train.episode_ids, train.tasks or [], strict=False):
        train_counts[task_name] = train_counts.get(task_name, 0) + 1
    # Window counts are not episode counts. Episode counts are the role sizes.
    episode_counts = {
        str(item.get("task")): len(item["roles"]["compressor_train"]) for item in manifests
    }
    extra_meta = {
        "tasks": [str(item.get("task")) for item in manifests],
        "dataset_paths": [str(path) for path in dataset_paths],
        "manifest_hashes": manifest_hashes,
        "balance_tasks": bool(args.balance_tasks),
        "hierarchical_batches": bool(args.hierarchical_batches),
        "tasks_per_batch": int(args.tasks_per_batch),
        "windows_per_task": int(args.windows_per_task),
        "same_task_loss": bool(args.hierarchical_batches),
        "per_task_validation": bool(args.hierarchical_batches),
        "validation_queries": int(args.validation_queries),
        "early_stopping_patience": int(namespace.early_stopping_patience),
        "min_epochs": int(args.min_epochs),
        "selection_window": int(args.selection_window),
        "validation_references": int(args.validation_references),
        "train_episodes_per_task": episode_counts,
        "train_windows_per_task": train_counts,
        "representation": _feature_representation(dataset_paths, args.feature_dir),
        "standardizer_sha256": file_sha256(standardizer_path),
        "standardizer_source_role": "compressor_train",
        "feature_normalization": "compressor_layernorm_fit_by_training",
        "external_standardizer_applied_to_last_h": False,
    }
    distance_fn = None
    objective = "action_dtw"
    checkpoint_name = None
    if sum((args.invariant, args.path_invariant, args.cmass_invariant)) > 1:
        raise SystemExit("choose only one of --invariant, --path-invariant, or --cmass-invariant")
    if args.path_invariant_scale and not args.path_invariant:
        raise SystemExit("--path-invariant-scale requires --path-invariant")
    if args.path_gripper_weight < 0:
        raise SystemExit("--path-gripper-weight must be non-negative")
    if args.cmass_gripper_weight < 0 or args.cmass_z_weight < 0:
        raise SystemExit("--cmass-gripper-weight and --cmass-z-weight must be non-negative")
    if args.command_correction and (args.invariant or args.path_invariant or args.cmass_invariant):
        raise SystemExit("--command-correction does not combine with invariant training")
    if args.command_correction:
        if encoders != ("last_h",):
            raise SystemExit("--command-correction trains last_h only")
        import torch

        from robot_memory.command_correction import CommandCorrectionNet

        feature_index = dataset_paths[0] / args.feature_dir / "index.json"
        signature = json.loads(feature_index.read_text())["action_norm"]
        namespace.action_mean = torch.tensor(signature["mean"], dtype=torch.float32, device=namespace.device)
        namespace.action_std = torch.tensor(signature["std"], dtype=torch.float32, device=namespace.device)
        namespace.correction_mode = args.command_correction
        namespace.transform_module = CommandCorrectionNet(
            int(namespace.embedding_dim),
            with_scale=args.command_correction == "similarity",
        )
        objective = f"action_dtw_command_{args.command_correction}"
        extra_meta = dict(extra_meta)
        extra_meta["transform_kind"] = (
            "command_similarity" if args.command_correction == "similarity" else "command_rigid"
        )
        extra_meta["command_correction"] = {
            "mode": args.command_correction,
            "xyz_correction": "added to every raw xyz command after z rotation and scale",
            "gripper": "unchanged",
            "angles": 16,
            "scales": [0.5, 0.75, 1.0, 1.5, 2.0] if args.command_correction == "similarity" else [1.0],
            "supervised_pairs": "same task, off diagonal",
        }
    if args.invariant:
        if encoders != ("last_kv",):
            raise SystemExit("--invariant trains last_kv only")
        import torch

        from robot_memory.action_invariant import ActionTransformNet, invariant_alignment

        index = json.loads((dataset / args.feature_dir / "index.json").read_text())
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
    if args.path_invariant:
        if encoders != ("last_h",):
            raise SystemExit("--path-invariant trains last_h only")
        import torch

        from robot_memory.action_invariant import ActionTransformNet, path_invariant_alignment

        index = json.loads((dataset / args.feature_dir / "index.json").read_text())
        signature = index["action_norm"]
        mean = torch.tensor(signature["mean"], dtype=torch.float32, device=namespace.device)
        std = torch.tensor(signature["std"], dtype=torch.float32, device=namespace.device)
        namespace.action_mean = mean
        namespace.action_std = std
        namespace.transform_module = None if args.path_no_transform else ActionTransformNet(int(namespace.embedding_dim))

        def distance_fn(actions):
            raw = actions * std + mean
            distances, scale, theta = path_invariant_alignment(
                raw,
                gripper_weight=float(args.path_gripper_weight),
                allow_scale=bool(args.path_invariant_scale),
            )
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
        temperatures["path_invariant"] = {
            "action_space": "unnormalized_cumulative_xyz_path_plus_gripper",
            "angles": 8,
            "scales": [0.5, 0.75, 1.0, 1.5, 2.0] if args.path_invariant_scale else [1.0],
            "gripper_weight": float(args.path_gripper_weight),
        }
        extra_meta = dict(extra_meta)
        extra_meta["path_invariant"] = dict(temperatures["path_invariant"])
        extra_meta["transform_kind"] = (
            None if args.path_no_transform else "path_rotation" if not args.path_invariant_scale else "path_similarity"
        )
        (output / "temperatures_path_invariant.json").write_text(json.dumps(temperatures, indent=2) + "\n")
        print(f"path-invariant tau_A={tau_a:.4f} tau_Z={temperatures['tau_z']}")
        objective = "path_invariant_action_dtw" if args.path_no_transform else "path_invariant_action_dtw_with_transform"
        checkpoint_name = "last_h_path_invariant"
    if args.cmass_invariant:
        if encoders != ("last_h",):
            raise SystemExit("--cmass-invariant trains last_h only")
        import torch

        from robot_memory.action_invariant import cmass_invariant_pairwise_dtw

        index = json.loads((dataset / args.feature_dir / "index.json").read_text())
        signature = index["action_norm"]
        mean = torch.tensor(signature["mean"], dtype=torch.float32, device=namespace.device)
        std = torch.tensor(signature["std"], dtype=torch.float32, device=namespace.device)

        def distance_fn(actions):
            raw = actions * std + mean
            return cmass_invariant_pairwise_dtw(
                raw,
                gripper_weight=float(args.cmass_gripper_weight),
                z_weight=float(args.cmass_z_weight),
                scale_invariant=not args.cmass_keep_scale,
            )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(namespace.seed))
        temperatures = dict(temperatures)
        if args.within_task_temperature and train.tasks:
            # Same rule as the plain shared compressor: median of per-task medians, cross-task pairs excluded.
            per_task = {}
            labels = list(train.tasks)
            for task in sorted(set(labels)):
                rows = torch.tensor([i for i, name in enumerate(labels) if name == task], dtype=torch.long)
                if len(rows) < 2:
                    continue
                rows = rows[torch.randperm(len(rows), generator=generator)[:128]]
                sample = distance_fn(train.actions.index_select(0, rows).to(namespace.device))
                eye = torch.eye(len(rows), dtype=torch.bool, device=sample.device)
                per_task[task] = float(sample[~eye].median().item())
            temperatures["tau_a"] = float(torch.tensor([per_task[t] for t in sorted(per_task)]).median().item())
            temperatures["tau_a_source"] = "within_task_median_cmass"
            temperatures["per_task_median_cmass"] = per_task
        else:
            take = min(128, train.actions.shape[0])
            choice = torch.randperm(train.actions.shape[0], generator=generator)[:take]
            sample = distance_fn(train.actions[choice].to(namespace.device))
            eye = torch.eye(take, dtype=torch.bool, device=sample.device)
            temperatures["tau_a"] = float(sample[~eye].median().item())
        temperatures["cmass_invariant"] = {
            "action_space": "unnormalized_cmass_angle_arc_length",
            "angle_normalization": "five-pass subtract-mean modulo-2pi",
            "scale_invariant": not args.cmass_keep_scale,
            "z_weight": float(args.cmass_z_weight),
            "gripper_weight": float(args.cmass_gripper_weight),
        }
        extra_meta = dict(extra_meta)
        extra_meta["cmass_invariant"] = dict(temperatures["cmass_invariant"])
        (output / "temperatures_cmass_invariant.json").write_text(json.dumps(temperatures, indent=2) + "\n")
        print(f"cMass-invariant tau_A={temperatures['tau_a']:.4f} tau_Z={temperatures['tau_z']}")
        objective = "cmass_invariant_aal_dtw"
        checkpoint_name = "last_h_cmass_invariant"
    if args.loss == "infonce":
        if args.invariant or args.path_invariant or args.cmass_invariant:
            raise SystemExit("--loss infonce does not combine with an invariant transform")
        objective = "single_positive_infonce"
    elif args.hierarchical_batches:
        objective = f"{objective}_hierarchical_same_task" if args.cmass_invariant else "action_dtw_hierarchical_same_task"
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
    if args.center_embeddings and args.ema_centered:
        raise SystemExit("--center-embeddings and --ema-centered are separate training modes")
    if args.ema_centered and not 0.0 <= args.ema_momentum < 1.0:
        raise SystemExit(f"--ema-momentum must be in [0, 1), got {args.ema_momentum}")
    if args.center_embeddings:
        objective = f"{objective}_centered"
        extra_meta = dict(extra_meta)
        extra_meta["centering"] = {
            "training": "each batch subtracts its normalized mean and L2-normalizes again before the loss and the command head",
            "deployment_mean": "mean of normalized compressor_train embeddings at the selected weights",
        }
    if args.ema_centered:
        objective = f"{objective}_ema_centered"
        extra_meta = dict(extra_meta)
        extra_meta["centering"] = {
            "training": "each batch subtracts stopgrad(EMA mean) and L2-normalizes again before the loss",
            "ema_momentum": float(args.ema_momentum),
            "deployment_mean": "EMA mean saved with the selected checkpoint",
            "initialization": "deterministic task-balanced sample of compressor_train before the first step",
        }
    for encoder in encoders:
        this_name = checkpoint_name
        if args.checkpoint_name:
            if len(encoders) != 1:
                raise SystemExit("--checkpoint-name requires a single --encoder")
            this_name = args.checkpoint_name
        elif args.loss == "infonce" and this_name is None:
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
            extra_meta=extra_meta,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
