"""The 100-episode expansion keeps the screen prefix and does not rewrite it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_visual_robustness_n100 import (  # noqa: E402
    EPISODES,
    copy_screen_rows,
    publication_ids,
)


def test_publication_ids_extend_the_screen():
    ids = [f"episode-{index:03d}" for index in range(120)]
    published = publication_ids(ids)
    assert len(published) == EPISODES
    assert published == ids[:EPISODES]
    assert published[:30] == ids[:30]


def test_publication_ids_reject_a_short_roster():
    try:
        publication_ids(["only-one"])
    except SystemExit as exc:
        assert "100" in str(exc)
    else:
        raise AssertionError("short roster was accepted")


def test_copy_reads_the_screen_and_writes_only_the_destination(tmp_path: Path):
    ids = [f"episode-{index:03d}" for index in range(30)]
    source = tmp_path / "screen" / "task.jsonl"
    dest = tmp_path / "n100" / "task.jsonl"
    source.parent.mkdir()
    source.write_text("".join(json.dumps({"episode_id": episode_id, "success": True}) + "\n" for episode_id in ids))
    before = source.stat().st_mtime_ns
    text = source.read_text()
    copied = copy_screen_rows(source, dest, ids)
    assert copied == 30
    assert source.read_text() == text
    assert source.stat().st_mtime_ns == before
    again = copy_screen_rows(source, dest, ids)
    assert again == 0
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    assert [row["episode_id"] for row in rows] == ids
    assert all(row["reused_from"] == str(source) for row in rows)
    assert source.stat().st_mtime_ns == before


def test_copy_rejects_a_screen_that_is_not_the_prefix(tmp_path: Path):
    source = tmp_path / "screen.jsonl"
    dest = tmp_path / "dest.jsonl"
    source.write_text(json.dumps({"episode_id": "other", "success": False}) + "\n")
    try:
        copy_screen_rows(source, dest, ["episode-000"])
    except SystemExit as exc:
        assert "finished" in str(exc)
    else:
        raise AssertionError("mismatched screen was copied")
    assert not dest.exists()
