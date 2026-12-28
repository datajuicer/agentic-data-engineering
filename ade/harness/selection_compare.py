"""Read-only comparisons of Data Selection realizations within one Run."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import AbstractSet, Sequence

from ade.memory.layout import RunLayout
from ade.memory.records import TrialRecordStore


_LABELS = ("source", "difficulty", "length_bin")


@dataclass(frozen=True)
class _Selection:
    pool: dict
    ids: frozenset[str]
    mean_tokens: float
    summary: dict


def _read_trial(store: TrialRecordStore, run_id: str, trial: str) -> _Selection:
    parts = trial.split("/")
    if len(parts) != 3:
        raise ValueError(f"expected coordinator/plan/trial, got {trial!r}")
    files = store.read_files(
        run_id=run_id, coordinator_id=parts[0], plan_id=parts[1], trial_id=parts[2]
    )
    if json.loads(files["manifest.json"]).get("trial") != f"{run_id}/{trial}":
        raise ValueError("Trial Record identity mismatch")
    report = json.loads(files.get("realization/final-realization.json", b"null"))
    if (
        not isinstance(report, dict)
        or report.get("schema_version") != "ade.data_selection_realization.v1"
    ):
        raise ValueError("no admitted Data Selection realization")
    pool = report.get("candidate_pool")
    if (
        not isinstance(pool, dict)
        or not isinstance(pool.get("source"), str)
        or not pool["source"].strip()
        or not isinstance(pool.get("stats"), dict)
    ):
        raise ValueError("missing candidate pool binding")
    selection = report.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("missing selection")
    ids = selection.get("selected_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(item, str) or not item.strip() for item in ids)
        or len(set(ids)) != len(ids)
        or type(selection.get("selection_size")) is not int
        or selection["selection_size"] != len(ids)
    ):
        raise ValueError("invalid or duplicate selected IDs or inconsistent selection size")
    tokens = selection.get("total_tokens")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("invalid total_tokens")
    mean = tokens / len(ids)
    summary = {
        "trial": trial,
        "realization_status": report.get("realization_status"),
        "total_tokens": tokens,
        "mean_token_length": mean,
        "group_statistics": selection.get("statistics"),
    }
    return _Selection(pool, frozenset(ids), mean, summary)


def _annotations(path: Path, wanted: AbstractSet[str]) -> dict[str, dict]:
    result = {}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error.msg}") from error
            key = row.get("trajectory_id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"{path}:{number}: invalid or duplicate trajectory_id")
            seen.add(key)
            if key not in wanted:
                continue
            for field in _LABELS:
                if row.get(field) is not None and not isinstance(row[field], str):
                    raise ValueError(f"{path}:{number}: expected a string for {field}")
            result[key] = {field: row.get(field) for field in _LABELS}
    return result


def _distribution(ids: AbstractSet[str], rows: dict[str, dict]) -> dict:
    result = {}
    for field in _LABELS:
        labels = Counter()
        for key in ids:
            value = (rows.get(key, {}).get(field) or "").strip()
            if value and value.lower() != "unlabeled":
                labels[value] += 1
        result[field] = {"counts": dict(labels), "missing": len(ids) - labels.total()}
    return result


def compare_selections(
    runs_root: Path,
    run_id: str,
    trial_a: str,
    trial_b: str,
    *,
    frequency_trials: Sequence[str] = (),
    metadata: Path | None = None,
) -> dict:
    """Compare B against A. Each distinct Trial contributes once to frequency."""
    store = TrialRecordStore(RunLayout(runs_root))
    trials: dict[str, _Selection] = {}
    frequency: Counter[str] = Counter()
    for trial in dict.fromkeys([trial_a, trial_b, *frequency_trials]):
        try:
            current = _read_trial(store, run_id, trial)
        except (OSError, ValueError) as error:
            raise ValueError(f"{trial}: {error}") from error
        if trials and current.pool != trials[trial_a].pool:
            raise ValueError(f"{trial}: candidate pool differs from {trial_a}")
        trials[trial] = current
        frequency.update(current.ids)

    a, b = trials[trial_a], trials[trial_b]
    shared = a.ids & b.ids
    added, removed = b.ids - a.ids, a.ids - b.ids
    result = {
        "run_id": run_id,
        "pool_check": "matching_recorded_bindings",
        "trial_a": a.summary,
        "trial_b": b.summary,
        "selected_a": len(a.ids),
        "selected_b": len(b.ids),
        "shared_samples": len(shared),
        "added_samples": len(added),
        "removed_samples": len(removed),
        "shared_ids": sorted(shared),
        "added_ids": sorted(added),
        "removed_ids": sorted(removed),
        "jaccard_similarity": len(shared) / len(a.ids | b.ids),
        "mean_token_length_change": b.mean_tokens - a.mean_tokens,
        "frequency_trials": list(trials),
        "frequency_trial_status": {
            trial: record.summary["realization_status"] for trial, record in trials.items()
        },
        "selection_frequency": dict(frequency),
    }
    if metadata is not None:
        rows = _annotations(metadata, a.ids | b.ids)
        result["annotations"] = {
            name: _distribution(ids, rows)
            for name, ids in (("a", a.ids), ("b", b.ids), ("added", added), ("removed", removed))
        }
    return result
