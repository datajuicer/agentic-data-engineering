"""Harness/Engine-owned realization of an admitted Data Selection artifact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol

from ade.tasks.data_selection.loader_contract import selected_dataset_entry
from ade.tasks.data_selection.ordered_rows import verify_ordered_rows
from ade.tasks.data_selection.selection_runtime import execute_selection_async


JudgeBatch = Callable[[list[dict[str, object]]], Awaitable[list[dict[str, object]]]]


class SelectionObjectStore(Protocol):
    def read_json(self, uri: str) -> dict[str, object]: ...

    def put_json_with_digest(self, uri: str, payload: dict[str, Any] | list[Any]) -> str: ...


@dataclass(frozen=True)
class SelectionRealization:
    selection: dict[str, object]
    selected_rows: tuple[dict[str, object], ...]


class SelectionRealizer:
    """Run the one canonical selector implementation against frozen inputs."""

    async def realize(
        self,
        script: bytes,
        candidate_inventory: bytes,
        training_dataset: bytes,
        *,
        select_size: int,
        judge_batch: JudgeBatch | None = None,
    ) -> SelectionRealization:
        selection, selected_rows = await execute_selection_async(
            script,
            candidate_inventory,
            training_dataset,
            select_size=select_size,
            judge_batch=judge_batch,
        )
        return SelectionRealization(selection, tuple(selected_rows))

    @staticmethod
    def publish_final_binding(
        io: SelectionObjectStore,
        realization: SelectionRealization,
        *,
        root_uri: str,
        dataset_name: str,
        candidate_pool_ref: str,
        pool_stats: Mapping[str, object],
    ) -> dict[str, object]:
        if not dataset_name:
            raise ValueError("SFT selection requires dataset_name")
        verify_ordered_rows(realization.selection, realization.selected_rows)
        root = root_uri.rstrip("/")
        selection_ref = f"{root}/selection-result.json"
        data_ref = f"{root}/selected-examples.json"
        info_ref = f"{root}/dataset_info.json"
        selection = realization.selection
        if "ordered_rows_sha256" in selection:
            selection = _preserve_legacy_selection(io, selection_ref, selection)
        input_sha256 = {
            "selection_ref": io.put_json_with_digest(selection_ref, selection),
            "data_ref": io.put_json_with_digest(data_ref, list(realization.selected_rows)),
            "info_ref": io.put_json_with_digest(
                info_ref, {dataset_name: selected_dataset_entry("selected-examples.json")}
            ),
        }
        return {
            "realization_status": "final",
            "data_ref": data_ref,
            "info_ref": info_ref,
            "selection_ref": selection_ref,
            "input_sha256": input_sha256,
            "candidate_pool_ref": candidate_pool_ref,
            "dataset_name": dataset_name,
            "pool_stats": dict(pool_stats),
        }


def _preserve_legacy_selection(
    io: SelectionObjectStore, uri: str, selection: dict[str, object]
) -> dict[str, object]:
    try:
        existing = io.read_json(uri)
    except FileNotFoundError:
        return selection
    if "ordered_rows_sha256" in existing:
        return selection
    legacy = {key: value for key, value in selection.items() if key != "ordered_rows_sha256"}
    return existing if existing == legacy else selection
