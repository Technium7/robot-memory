"""Dataset roles for one task's compressor split.

The five roles are disjoint in episode id and in the measured Meta-World
object/goal configuration. Compressor gradients read ``compressor_train``
only. Checkpoint selection reads ``compressor_val`` only. A manifest may
describe any supported task. Push-wall still requires both object and target
to vary. Tasks such as bin-picking keep a fixed goal, so any one of the
object position, target, or goal is enough there.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DEMO_ROLES = ("compressor_train", "compressor_val", "retrieval_test", "memory_pool")
ALL_ROLES = DEMO_ROLES + ("online_eval",)
TRAIN_UPDATE_ROLES = ("compressor_train",)
SELECTION_ROLES = ("compressor_val",)
FORBIDDEN_IN_MEMORY = ("compressor_train", "compressor_val", "retrieval_test", "online_eval")


def _rounded(values: Any) -> tuple[float, ...]:
    return tuple(round(float(value), 6) for value in values)


def config_fingerprint(scene: dict[str, Any], *, version: int = 1, task: str | None = None) -> str:
    """Fingerprint the reset. Version 1 is the historical push-wall string.

    ``goal`` on push-wall stays fixed. ``obj_init_pos`` and ``_target_pos``
    are the fields the scene probe records as varying, so those are the
    configuration identity. Rounding keeps float noise from splitting one
    reset into two ids. Version 2 adds the task name and the goal so a fixed
    target on one task cannot collide with another task's reset.
    """
    if "obj_init_pos" not in scene or "_target_pos" not in scene:
        raise ValueError("scene is missing obj_init_pos or _target_pos")
    parts = [f"obj={_rounded(scene['obj_init_pos'])}", f"target={_rounded(scene['_target_pos'])}"]
    if int(version) <= 1:
        return "|".join(parts)
    if int(version) != 2:
        raise ValueError(f"fingerprint version must be 1 or 2, got {version}")
    if not task:
        raise ValueError("fingerprint version 2 requires a task name")
    parts.insert(0, f"task={task}")
    if "goal" in scene and scene["goal"] is not None:
        parts.append(f"goal={_rounded(scene['goal'])}")
    return "|".join(parts)


def episode_ids(manifest: dict[str, Any], role: str) -> list[str]:
    if role not in ALL_ROLES:
        raise KeyError(f"unknown dataset role {role!r}")
    return list(manifest["roles"][role])


def validate_manifest(manifest: dict[str, Any], root: Path | None = None) -> None:
    """Raise ``ValueError`` when roles share an episode or a configuration."""
    if set(manifest.get("roles", {})) != set(ALL_ROLES):
        raise ValueError(f"manifest roles must be {ALL_ROLES}")
    seen_ids: dict[str, str] = {}
    seen_configs: dict[str, str] = {}
    seen_seeds: dict[int, str] = {}
    for role in ALL_ROLES:
        ids = episode_ids(manifest, role)
        if len(ids) != len(set(ids)):
            raise ValueError(f"{role} contains duplicate episode ids")
        for episode_id in ids:
            if episode_id in seen_ids:
                raise ValueError(f"episode {episode_id} is in both {seen_ids[episode_id]} and {role}")
            seen_ids[episode_id] = role
            record = manifest["episodes"][episode_id]
            if record["role"] != role:
                raise ValueError(f"{episode_id} role field is {record['role']}, listed under {role}")
            fingerprint = record["config_fingerprint"]
            if fingerprint in seen_configs:
                raise ValueError(
                    f"configuration {fingerprint} is in both {seen_configs[fingerprint]} and {role}"
                )
            seen_configs[fingerprint] = role
            seed = int(record["seed"])
            if seed in seen_seeds:
                raise ValueError(f"seed {seed} is in both {seen_seeds[seed]} and {role}")
            seen_seeds[seed] = role
            record_task = record.get("task")
            manifest_task = manifest.get("task")
            if record_task is not None and manifest_task is not None and record_task != manifest_task:
                raise ValueError(f"{episode_id} task {record_task} does not match manifest task {manifest_task}")
            if role in DEMO_ROLES and not record.get("success", False):
                raise ValueError(f"demo episode {episode_id} is not successful")
            if role == "online_eval" and record.get("has_demo", False):
                raise ValueError(f"online episode {episode_id} stores a demonstration")
            if root is not None and not _manifest_only():
                _check_episode_files(root, episode_id, record)
        expected = manifest.get("expected_sizes", {}).get(role)
        if expected is not None and len(ids) != int(expected):
            raise ValueError(f"{role} has {len(ids)} episodes, expected {expected}")

    positions = [manifest["episodes"][episode_id]["scene"] for episode_id in seen_ids]
    if len(positions) >= 2:
        from robot_memory.scene import varying_fields

        changed = varying_fields(positions)
        task = manifest.get("task")
        if task in (None, "push-wall-v3"):
            if "obj_init_pos" not in changed or "_target_pos" not in changed:
                raise ValueError(
                    "reset configurations do not vary in obj_init_pos and _target_pos; "
                    f"fields that vary: {changed}"
                )
        elif "obj_init_pos" not in changed and "_target_pos" not in changed and "goal" not in changed:
            raise ValueError(
                "reset configurations do not vary in object or goal position; "
                f"fields that vary: {changed}"
            )


def assert_memory_episode_ids(memory_ids: set[str] | list[str], manifest: dict[str, Any]) -> None:
    """Memory banks may contain only ``memory_pool`` episodes."""
    bank = set(memory_ids)
    pool = set(episode_ids(manifest, "memory_pool"))
    if not bank <= pool:
        extra = sorted(bank - pool)
        raise AssertionError(f"memory bank contains episodes outside memory_pool: {extra[:8]}")
    for role in FORBIDDEN_IN_MEMORY:
        overlap = bank & set(episode_ids(manifest, role))
        if overlap:
            raise AssertionError(f"memory bank overlaps {role}: {sorted(overlap)[:8]}")


def assert_memory_entries_by_task(
    entries: list[tuple[str, str]],
    manifests: dict[str, dict[str, Any]],
) -> None:
    """Each ``(task, episode_id)`` must come from that task's memory pool."""
    grouped: dict[str, set[str]] = {}
    for task, episode_id in entries:
        grouped.setdefault(str(task), set()).add(str(episode_id))
    for task, episode_ids in grouped.items():
        if task not in manifests:
            raise AssertionError(f"memory entry task {task} has no manifest")
        assert_memory_episode_ids(episode_ids, manifests[task])


def assert_roles_allowed(roles: list[str] | tuple[str, ...], allowed: tuple[str, ...]) -> None:
    extra = [role for role in roles if role not in allowed]
    if extra:
        raise AssertionError(f"this step cannot read roles {extra}; allowed roles are {allowed}")


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    validate_manifest(manifest, path.parent)
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    validate_manifest(manifest, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def manifest_sha256(path: Path) -> str:
    return file_sha256(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_episode_files(root: Path, episode_id: str, record: dict[str, Any]) -> None:
    directory = root / "episodes" / episode_id
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise ValueError(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text())
    if meta.get("episode_id") != episode_id or meta.get("role") != record["role"]:
        raise ValueError(f"{episode_id} meta.json does not match the manifest")
    if meta.get("config_fingerprint") != record["config_fingerprint"]:
        raise ValueError(f"{episode_id} fingerprint does not match the manifest")
    if meta.get("task") is not None and record.get("task") is not None and meta.get("task") != record.get("task"):
        raise ValueError(f"{episode_id} task does not match the manifest")
    actions = directory / "actions.npy"
    if record["role"] in DEMO_ROLES and not actions.exists():
        raise ValueError(f"demo episode {episode_id} is missing actions.npy")
    if record["role"] == "online_eval" and actions.exists():
        raise ValueError(f"online episode {episode_id} has an actions file")
        raise AssertionError(f"this step cannot read roles {extra}; allowed roles are {allowed}")


def _manifest_only() -> bool:
    """Opt-in for checkouts that have a published manifest and cached features but no raw episodes.

    Role, seed, fingerprint, and success checks still run. Only the per-episode
    meta.json and actions.npy check is skipped, because those files are not shared.
    """
    import os

    return os.environ.get("ROBOT_MEMORY_MANIFEST_ONLY") == "1"
