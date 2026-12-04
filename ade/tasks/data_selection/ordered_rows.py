"""Bind trajectory IDs to the exact training rows in selector order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json


def ordered_rows_sha256(
    trajectory_ids: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> str:
    """Hash newline-delimited JSON pairs of trajectory ID and training record."""
    digest = hashlib.sha256()
    for trajectory_id, row in zip(trajectory_ids, rows, strict=True):
        pair = json.dumps(
            [trajectory_id, row], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest.update(pair.encode("utf-8") + b"\n")
    return digest.hexdigest()


def verify_ordered_rows(
    selection: Mapping[str, object], rows: Sequence[Mapping[str, object]]
) -> None:
    if "ordered_rows_sha256" not in selection:
        return  # Accept realizations persisted before ordered rows were recorded.
    ids = selection.get("selected_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != len(rows)
        or any(not isinstance(item, str) or not item for item in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Data Selection ordered rows require unique trajectory IDs")
    if ordered_rows_sha256(ids, rows) != selection["ordered_rows_sha256"]:
        raise ValueError("Data Selection ordered rows SHA-256 mismatch")
