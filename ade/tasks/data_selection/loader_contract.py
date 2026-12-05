"""LlamaFactory's dataset descriptor for an ordered ADE training pack."""

import hashlib
import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def selected_dataset_entry(file_name: str) -> dict[str, object]:
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "conversations"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }


def verify_loader_dataset(
    info_path: Path, dataset_name: str, data_path: Path, *, info_bytes: bytes | None = None
) -> dict[str, Any]:
    # The audited data file must be the one LlamaFactory loads for this name.
    if (info_path.parent / "dataset_info.json").resolve() != info_path:
        raise ValueError("SFT training info_ref must point to dataset_info.json")
    if not dataset_name.strip() or "," in dataset_name:
        raise ValueError("SFT training requires exactly one bound dataset name")
    info = json.loads(info_path.read_bytes() if info_bytes is None else info_bytes)
    entry = info.get(dataset_name.strip()) if isinstance(info, dict) else None
    if not isinstance(entry, dict):
        raise ValueError("SFT training dataset name is missing from dataset_info.json")
    if entry.keys() & {"hf_hub_url", "ms_hub_url", "om_hub_url", "script_url", "cloud_file_name"}:
        raise ValueError("SFT training dataset must load the bound local file")
    file_name = entry.get("file_name")
    if not isinstance(file_name, str) or (info_path.parent / file_name).resolve() != data_path:
        raise ValueError("SFT training dataset_info.json file_name does not match data_ref")
    if entry.get("num_samples") is not None:
        raise ValueError("SFT training dataset_info.json must omit num_samples to preserve selection order")
    if entry.get("split", "train") != "train" or entry.get("ranking", False) is not False:
        raise ValueError("SFT training dataset_info.json requires the full train split without ranking")
    selected_entry = selected_dataset_entry(file_name)
    for field in ("formatting", "columns", "tags"):
        if entry.get(field) != selected_entry[field]:
            raise ValueError(f"SFT training dataset_info.json {field} differs from the selected pack format")
    return entry


@contextmanager
def stage_verified_sft_dataset(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Give the training launcher a per-attempt copy of the verified dataset."""
    expected = request.get("bound_dataset_sha256")
    if expected is None:
        yield request
        return

    data_path = Path(request["data_file"]).resolve()
    info_path = (Path(request["dataset_dir"]) / "dataset_info.json").resolve()
    dataset_name = request["dataset_name"].strip()
    info_bytes = info_path.read_bytes()
    if hashlib.sha256(info_bytes).hexdigest() != expected["info_ref"]:
        raise ValueError("SFT launch input SHA-256 mismatch for info_ref")
    entry = verify_loader_dataset(info_path, dataset_name, data_path, info_bytes=info_bytes)

    # The run directory is shared by the Engine and the training workers.
    run_dir = Path(request["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sft-input-", dir=run_dir) as directory:
        snapshot = Path(directory)
        snapshot_file = snapshot / f"training-data{data_path.suffix}"
        digest = hashlib.sha256()
        with data_path.open("rb") as source, snapshot_file.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
                digest.update(block)
        if digest.hexdigest() != expected["data_ref"]:
            raise ValueError("SFT launch input SHA-256 mismatch for data_ref")
        local_entry = {**entry, "file_name": snapshot_file.name}
        (snapshot / "dataset_info.json").write_text(
            json.dumps({dataset_name: local_entry}, ensure_ascii=False), encoding="utf-8"
        )
        yield {**request, "data_file": str(snapshot_file), "dataset_dir": str(snapshot)}
