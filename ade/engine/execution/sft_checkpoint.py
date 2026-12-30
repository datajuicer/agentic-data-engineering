"""Local SFT checkpoint validation and finalization without Ray workers."""

import json
import math
from pathlib import Path
import re


_MODEL_WEIGHT_LAYOUTS = (
    ("model.safetensors", re.compile(r"model-\d+-of-\d+\.safetensors")),
    ("pytorch_model.bin", re.compile(r"pytorch_model-\d+-of-\d+\.bin")),
)


def _has_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def require_sft_checkpoint_weights(path: Path) -> None:
    """Check the required files for the selected weight layout."""
    adapter = path / "adapter_config.json"
    adapter_weights = [path / name for name in ("adapter_model.safetensors", "adapter_model.bin")]
    if adapter.exists() or any(weight.exists() for weight in adapter_weights):
        weight = next((weight for weight in adapter_weights if weight.exists()), None)
        if _has_nonempty_file(adapter) and weight is not None and _has_nonempty_file(weight):
            return
        raise ValueError(f"SFT checkpoint has incomplete adapter weights: {path}")
    for filename, shard_pattern in _MODEL_WEIGHT_LAYOUTS:
        single = path / filename
        if single.exists():
            if _has_nonempty_file(single):
                return
            raise ValueError(f"SFT checkpoint weight file is empty or invalid: {single}")
        index = path / f"{filename}.index.json"
        if index.exists():
            try:
                weight_map = json.loads(index.read_bytes())["weight_map"]
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"SFT checkpoint has an invalid weight index: {index}") from exc
            if not isinstance(weight_map, dict) or not weight_map or any(
                not isinstance(shard, str) or not shard_pattern.fullmatch(shard)
                for shard in weight_map.values()
            ):
                raise ValueError(f"SFT checkpoint has an invalid shard map: {index}")
            for shard in sorted(set(weight_map.values())):
                if not _has_nonempty_file(path / shard):
                    raise ValueError(f"SFT checkpoint weight shard is missing or empty: {path / shard}")
            return
    raise ValueError(f"SFT checkpoint has no complete weight layout: {path}")


def _checked_position(
    state_path: Path, step_key: str, final_step: int, final_epoch: int
) -> bytes:
    try:
        state_bytes = state_path.read_bytes()
        state = json.loads(state_bytes)
        observed_step = state[step_key]
        observed_epoch = state["epoch"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"SFT final Trainer state is missing or invalid: {state_path}") from exc
    if (
        type(observed_step) is not int
        or observed_step != final_step
        or type(observed_epoch) not in (int, float)
        or not math.isclose(observed_epoch, final_epoch, rel_tol=0.0, abs_tol=1.0e-6)
    ):
        raise RuntimeError(
            f"SFT state {state_path} records step {observed_step!r}, epoch {observed_epoch!r}; "
            f"expected step {final_step}, epoch {final_epoch}"
        )
    return state_bytes


def _materialize_final_sft_checkpoint(
    output_dir: str | Path,
    *,
    final_step: int,
    final_epoch: int,
) -> Path:
    root = Path(output_dir)
    normalized_epoch = root / f"epoch-{final_epoch:03d}"
    target = root / f"checkpoint-{final_step}"
    # A valid root state cannot vouch for the checkpoint being returned.
    root_state = root / "trainer_state.json"
    if normalized_epoch.is_dir():
        source = normalized_epoch
        _checked_position(source / "checkpoint_position.json", "train_step", final_step, final_epoch)
    elif target.is_dir():
        source = target
        _checked_position(source / "trainer_state.json", "global_step", final_step, final_epoch)
    else:
        source = root
        state_bytes = _checked_position(root_state, "global_step", final_step, final_epoch)
    if source != root and root_state.exists():
        _checked_position(root_state, "global_step", final_step, final_epoch)
    try:
        require_sft_checkpoint_weights(source)
    except (OSError, ValueError) as exc:
        raise RuntimeError(str(exc)) from exc
    if source != root:
        return source
    model_names = {
        "adapter_config.json",
        "adapter_model.bin",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
    }
    candidates = [
        path
        for path in root.iterdir()
        if path.is_file()
        and (
            path.name in model_names
            or re.fullmatch(
                r"(?:model|pytorch_model)-\d+-of-\d+\.(?:safetensors|bin)",
                path.name,
            )
        )
    ]
    target.mkdir(parents=False)
    for path in candidates:
        path.replace(target / path.name)
    (target / "trainer_state.json").write_bytes(state_bytes)
    return target
