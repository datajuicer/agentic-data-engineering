"""Look up declared data-selection candidate records by identity."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO


def _artifact_path(experiment_root: Path, artifact: dict[str, Any]) -> Path:
    name = artifact.get("path")
    if not isinstance(name, str) or "\\" in name or ":" in name:
        raise ValueError("Analyzer candidate artifact path is invalid")
    relative = PurePosixPath(name)
    if relative.parts[:2] != ("experiment", "artifacts") or ".." in relative.parts:
        raise ValueError("Analyzer candidate artifact path is invalid")
    target = experiment_root.joinpath(*relative.parts[1:]).resolve()
    if not target.is_relative_to(experiment_root) or not target.is_file():
        raise ValueError("Analyzer candidate artifact is unavailable")
    return target


def _index_entries(binding: dict[str, Any], index: bytes) -> dict[str, Any]:
    parsed = json.loads(index)
    if not isinstance(parsed, dict) or parsed.get("schema_version") != "ade.sft_candidate_index.v1":
        raise ValueError("Analyzer candidate index schema is invalid")
    expected = {key: binding.get(key) for key in ("sha256", "size_bytes", "record_count")}
    entries = parsed.get("records")
    if not isinstance(entries, dict) or parsed.get("candidate_pool") != expected or len(entries) != expected["record_count"]:
        raise ValueError("Analyzer candidate index binding differs from the pool")
    return entries


def _indexed_records(
    pool: BinaryIO, pool_size: int, entries: dict[str, Any], ids: set[str]
) -> dict[str, dict[str, Any]]:
    found = {}
    for record_id in ids:
        entry = entries.get(record_id)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid candidate index entry: {record_id}")
        offset, size = entry.get("offset"), entry.get("size_bytes")
        if (
            type(offset) is not int or type(size) is not int
            or offset < 0 or size <= 0 or offset + size > pool_size
        ):
            raise ValueError(f"Invalid candidate byte range: {record_id}")
        pool.seek(offset)
        raw = pool.read(size)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise ValueError(f"Candidate record digest mismatch: {record_id}")
        row = json.loads(raw)
        if not isinstance(row, dict) or row.get("record_id") != record_id:
            raise ValueError(f"Candidate record identity mismatch: {record_id}")
        found[record_id] = row
    return found


def _scan_records(
    pool: BinaryIO, binding: dict[str, Any], ids: set[str]
) -> dict[str, dict[str, Any]]:
    digest = hashlib.sha256()
    found = {}
    count = 0
    for raw in pool:
        digest.update(raw)
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict) or not isinstance(row.get("record_id"), str):
            raise ValueError("Analyzer candidate pool row is invalid")
        count += 1
        if row["record_id"] in ids:
            if row["record_id"] in found:
                raise ValueError(f"Duplicate candidate record: {row['record_id']}")
            found[row["record_id"]] = row
    if digest.hexdigest() != binding.get("sha256") or count != binding.get("record_count"):
        raise ValueError("Analyzer candidate pool digest or record count differs from its binding")
    return found


@contextmanager
def open_candidate_lookup(
    experiment_root: Path, *, manifest_sha256: str | None = None
) -> Iterator[Callable[[list[str]], list[dict[str, Any]]]]:
    """Open a scoped reader that verifies the manifest and index once per session.

    Use the yielded callable for sequential requests inside the context. Each
    indexed candidate is checked against its recorded digest on every request.
    """
    root = experiment_root.resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    if manifest_sha256 is not None and hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha256:
        raise ValueError("Analyzer manifest differs from the candidate lookup pin")
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artifacts"), list):
        raise ValueError("Analyzer candidate artifact manifest is invalid")
    artifacts = [item for item in manifest["artifacts"] if isinstance(item, dict)]
    pools = [item for item in artifacts if item.get("kind") == "candidate_pool"]
    indexes = [item for item in artifacts if item.get("kind") == "candidate_pool_index"]
    if len(pools) != 1 or len(indexes) > 1:
        raise ValueError("Analyzer requires one candidate pool and at most one index")
    pool = pools[0]
    source = _artifact_path(root, pool)
    # Indexed reads use byte ranges and verify the bytes returned by each read.
    # Keep buffered iteration for historic packages that scan the whole file.
    with source.open("rb", buffering=0 if indexes else -1) as stream:
        size = os.fstat(stream.fileno()).st_size
        if size != pool.get("size_bytes"):
            raise ValueError("Analyzer candidate pool size differs from its binding")
        entries = None
        if indexes:
            index = indexes[0]
            content = _artifact_path(root, index).read_bytes()
            if len(content) != index.get("size_bytes") or hashlib.sha256(content).hexdigest() != index.get("sha256"):
                raise ValueError("Analyzer candidate index bytes differ from its binding")
            entries = _index_entries(pool, content)
            del content

        def read(record_ids: list[str]) -> list[dict[str, Any]]:
            if not record_ids or any(not isinstance(item, str) or not item for item in record_ids):
                raise ValueError("Candidate record IDs must be non-empty strings")
            ids = set(record_ids)
            if entries is None:
                stream.seek(0)
                found = _scan_records(stream, pool, ids)
            else:
                found = _indexed_records(stream, size, entries, ids)
            missing = sorted(ids - found.keys())
            if missing:
                raise ValueError(f"Unknown candidate record IDs: {missing}")
            return [found[item] for item in record_ids]

        yield read


def lookup_candidates(
    experiment_root: Path, record_ids: list[str], *, manifest_sha256: str | None = None
) -> list[dict[str, Any]]:
    """Read candidate records in request order from an Analyzer experiment package."""
    if not record_ids or any(not isinstance(item, str) or not item for item in record_ids):
        raise ValueError("Candidate record IDs must be non-empty strings")
    with open_candidate_lookup(experiment_root, manifest_sha256=manifest_sha256) as read:
        return read(record_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--record-id", action="append", required=True)
    parser.add_argument("--manifest-sha256", help="Expected digest of the Analyzer manifest")
    args = parser.parse_args()
    try:
        rows = lookup_candidates(args.experiment, args.record_id, manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    main()
