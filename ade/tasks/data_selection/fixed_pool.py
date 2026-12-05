"""Build the canonical full OpenThoughts SFT selection pool."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
import hashlib
from io import BufferedReader, BytesIO, FileIO, RawIOBase
import json
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO, Iterator, Mapping

from ade.tasks.data_selection.jsonl import iter_jsonl_lines


CANONICAL_SFT_CUTOFF_LEN = 16_384
THINKING_TOKENS = ("<think>", "</think>")
TOKENIZER_FILES_SHA256 = "tokenizer_files_sha256"
_SOURCE_DIGEST_FIELD = "fixed_training_data_sha256"
_TOKENIZER_BATCH_ROWS = 128
_TOKENIZER_BATCH_CHARS = 256 * 1024
_POOL_CACHE_MAX_ENTRIES = 8
_POOL_CACHE_MAX_BYTES = 256 * 1024 * 1024
_PoolArtifacts = tuple[bytes, bytes, dict[str, int | str]]
_PoolCacheKey = tuple[str, str, str, int, str, str]
_fixed_pool_cache: OrderedDict[_PoolCacheKey, _PoolArtifacts] = OrderedDict()
_fixed_pool_builds: dict[_PoolCacheKey, Future[_PoolArtifacts]] = {}
_fixed_pool_cache_bytes = 0
_fixed_pool_cache_lock = Lock()
_CACHEABLE_TOKENIZER_CLASSES = {"PreTrainedTokenizerFast", "Qwen2Tokenizer", "Qwen2TokenizerFast"}
_TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "vocab.json",
)


def normalize_source_sha256(value: object) -> str:
    if isinstance(value, str):
        digest = value.lower()
        if len(digest) == 64 and all(char in "0123456789abcdef" for char in digest):
            return digest
    raise ValueError(
        f"task.data.{_SOURCE_DIGEST_FIELD} must be a 64-digit SHA-256 hex digest"
    )


def verify_source_sha256(actual_sha256: object, expected_sha256: object) -> None:
    expected = normalize_source_sha256(expected_sha256)
    if actual_sha256 != expected:
        raise ValueError(
            f"task.data.{_SOURCE_DIGEST_FIELD} mismatch: "
            f"expected={expected}, actual={actual_sha256}"
        )


def read_fixed_pool_candidate_ids(data: Mapping[str, object]) -> list[str]:
    """Read canonical baseline IDs without loading a tokenizer."""
    source_path = data.get("fixed_training_data")
    if not isinstance(source_path, str) or not source_path:
        raise ValueError("Data Selection fixed pool binding is incomplete")
    with FileIO(source_path, "r") as source:
        reader = _HashingReader(source)
        with BufferedReader(reader) as buffered:
            candidate_ids = [
                _trajectory_id(row_index)
                for row_index, line in enumerate(iter_jsonl_lines(buffered))
                if line.strip()
            ]
        if _SOURCE_DIGEST_FIELD in data:
            verify_source_sha256(reader.digest.hexdigest(), data[_SOURCE_DIGEST_FIELD])
    _verify_pool_size(len(candidate_ids), data.get("pool_size"))
    return candidate_ids


def build_fixed_pool_from_task(
    task_config: Mapping[str, object],
) -> tuple[bytes, bytes, dict[str, int | str]]:
    data = task_config.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("Data Selection task config requires data")
    source_path = data.get("fixed_training_data")
    pool_size = data.get("pool_size")
    model_path = task_config.get("base_model")
    prompt_protocol = task_config.get("prompt_protocol")
    if (
        not isinstance(source_path, str)
        or not isinstance(model_path, str)
        or not isinstance(prompt_protocol, Mapping)
        or prompt_protocol.get("mode") != "chat_template"
        or not isinstance(prompt_protocol.get("system_prompt"), Mapping)
    ):
        raise ValueError("Data Selection fixed pool binding is incomplete")
    system_prompt = prompt_protocol["system_prompt"].get("content")
    if not isinstance(system_prompt, str) or not system_prompt:
        raise ValueError("Data Selection fixed pool system prompt is missing")
    expected_sha256 = (
        normalize_source_sha256(data[_SOURCE_DIGEST_FIELD])
        if _SOURCE_DIGEST_FIELD in data
        else None
    )
    inventory, training, stats = build_fixed_pool(
        source_path, model_path, system_prompt, expected_sha256=expected_sha256
    )
    _verify_pool_size(stats["source_rows"], pool_size)
    return inventory, training, stats


def _verify_pool_size(source_rows: object, pool_size: object) -> None:
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("Data Selection task.data.pool_size must be positive")
    if source_rows != pool_size:
        raise ValueError(
            "Data Selection fixed pool row count does not match task.data.pool_size: "
            f"expected={pool_size}, actual={source_rows}"
        )


def build_fixed_pool(
    source_path: str,
    model_path: str,
    system_prompt: str,
    cutoff_len: int = CANONICAL_SFT_CUTOFF_LEN,
    *,
    expected_sha256: str | None = None,
) -> tuple[bytes, bytes, dict[str, int | str]]:
    """Return all source rows; LlamaFactory owns cutoff-time truncation."""

    if cutoff_len != CANONICAL_SFT_CUTOFF_LEN:
        raise ValueError(
            f"canonical SFT cutoff_len must be {CANONICAL_SFT_CUTOFF_LEN}"
        )
    with Path(source_path).open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if expected_sha256 is not None:
        verify_source_sha256(source_sha256, expected_sha256)
    tokenizer_sha256 = local_tokenizer_sha256(model_path)
    build = _build_fixed_pool_cached if tokenizer_sha256 is not None else _build_fixed_pool_checked
    inventory, training, stats = build(
        source_path, model_path, system_prompt, cutoff_len, source_sha256, tokenizer_sha256
    )
    return inventory, training, stats.copy()


def local_tokenizer_sha256(model_path: str | Path) -> str | None:
    """Fingerprint the supported local fast tokenizer layouts used by this task."""
    root = Path(model_path)
    if not (root / "tokenizer.json").is_file() or not (root / "tokenizer_config.json").is_file():
        return None
    config_bytes = (root / "tokenizer_config.json").read_bytes()
    tokenizer_config = json.loads(config_bytes)
    if (
        tokenizer_config.get("tokenizer_class") not in _CACHEABLE_TOKENIZER_CLASSES
        or tokenizer_config.get("auto_map")
        or tokenizer_config.get("fast_tokenizer_files")
    ):
        return None
    model_config_path = root / "config.json"
    model_config = model_config_path.read_bytes() if model_config_path.is_file() else b""
    if model_config and json.loads(model_config).get("auto_map"):
        return None
    file_hashes = {"tokenizer_config.json": hashlib.sha256(config_bytes).hexdigest()}
    if model_config:
        file_hashes["config.json"] = hashlib.sha256(model_config).hexdigest()
    paths = [root / name for name in _TOKENIZER_FILES]
    paths.extend((root / "additional_chat_templates").glob("*.jinja"))
    for path in paths:
        if path.is_file():
            with path.open("rb") as stream:
                file_hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode("utf-8")).hexdigest()


def _build_fixed_pool_checked(
    source_path: str,
    model_path: str,
    system_prompt: str,
    cutoff_len: int,
    source_sha256: str,
    tokenizer_sha256: str | None,
) -> tuple[bytes, bytes, dict[str, int | str]]:
    with FileIO(source_path, "r") as source:
        reader = _HashingReader(source)
        with BufferedReader(reader) as buffered:
            result = _compile_fixed_pool(buffered, model_path, system_prompt, cutoff_len)
        if reader.digest.hexdigest() != source_sha256:
            raise ValueError("Data Selection fixed pool changed while it was being read")
    inventory, training, stats = result
    if tokenizer_sha256 is not None:
        if local_tokenizer_sha256(model_path) != tokenizer_sha256:
            raise ValueError("Data Selection tokenizer changed while the fixed pool was being compiled")
        stats[TOKENIZER_FILES_SHA256] = tokenizer_sha256
    return inventory, training, {_SOURCE_DIGEST_FIELD: source_sha256, **stats}


def _build_fixed_pool_cached(
    source_path: str,
    model_path: str,
    system_prompt: str,
    cutoff_len: int,
    source_sha256: str,
    tokenizer_sha256: str,
) -> _PoolArtifacts:
    global _fixed_pool_cache_bytes

    key = (source_path, model_path, system_prompt, cutoff_len, source_sha256, tokenizer_sha256)
    with _fixed_pool_cache_lock:
        cached = _fixed_pool_cache.get(key)
        if cached is not None:
            _fixed_pool_cache.move_to_end(key)
            return cached
        pending = _fixed_pool_builds.get(key)
        build_here = pending is None
        if pending is None:
            pending = Future()
            _fixed_pool_builds[key] = pending

    # Compile outside the lock so different pool versions can be built concurrently.
    if not build_here:
        return pending.result()

    try:
        result = _build_fixed_pool_checked(*key)
        size = len(result[0]) + len(result[1])
        if size <= _POOL_CACHE_MAX_BYTES:
            with _fixed_pool_cache_lock:
                while (
                    len(_fixed_pool_cache) >= _POOL_CACHE_MAX_ENTRIES
                    or _fixed_pool_cache_bytes + size > _POOL_CACHE_MAX_BYTES
                ):
                    _, (old_inventory, old_training, _) = _fixed_pool_cache.popitem(last=False)
                    _fixed_pool_cache_bytes -= len(old_inventory) + len(old_training)
                _fixed_pool_cache[key] = result
                _fixed_pool_cache_bytes += size
    except BaseException as error:
        with _fixed_pool_cache_lock:
            del _fixed_pool_builds[key]
            pending.set_exception(error)
        raise
    else:
        with _fixed_pool_cache_lock:
            del _fixed_pool_builds[key]
            pending.set_result(result)
        return result


class _HashingReader(RawIOBase):
    """Track the exact source bytes consumed by the JSONL decoder."""

    def __init__(self, source: FileIO) -> None:
        super().__init__()
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
        return size


def _compile_fixed_pool(
    source: BinaryIO,
    model_path: str,
    system_prompt: str,
    cutoff_len: int,
) -> tuple[bytes, bytes, dict[str, int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(THINKING_TOKENS)}
    )
    inventory = BytesIO()
    training = BytesIO()
    row_count = 0
    truncated_rows = 0
    for batch in _tokenizer_batches(source, system_prompt):
        token_ids = tokenizer.apply_chat_template(
            [messages for _, messages in batch],
            tokenize=True,
            add_generation_prompt=False,
        )
        for (row_index, rendered_messages), ids in zip(batch, token_ids, strict=True):
            messages = rendered_messages[1:]
            rendered_token_count = len(ids)
            will_truncate = rendered_token_count > cutoff_len
            truncated_rows += will_truncate
            effective_token_count = min(rendered_token_count, cutoff_len)
            trajectory_id = _trajectory_id(row_index)
            _write_jsonl_row(
                inventory,
                {
                    "candidate_id": trajectory_id,
                    "problem_id": trajectory_id,
                    "trajectory_ids": [trajectory_id],
                    "token_count": effective_token_count,
                    "domain": "math_code_science",
                    "difficulty": "unlabeled",
                    "length_bin": _length_bin(effective_token_count),
                    "quality_score": 1.0,
                }
            )
            _write_jsonl_row(
                training,
                {
                    "trajectory_id": trajectory_id,
                    "conversations": [
                        {"from": message["role"], "value": message["content"]}
                        for message in messages
                    ],
                    "target_contract": {
                        "starts_with_open_tag": True,
                        "paired_thinking_tags": True,
                        "nonempty_final_answer": True,
                        "source_rendered_token_count": rendered_token_count,
                        "training_cutoff_len": cutoff_len,
                        "will_truncate": will_truncate,
                    },
                }
            )
            row_count += 1
    if row_count == 0:
        raise ValueError("canonical SFT fixed pool has no rows")
    return (
        inventory.getvalue(),
        training.getvalue(),
        {
            "source_rows": row_count,
            "training_rows": row_count,
            "truncated_rows": truncated_rows,
            "cutoff_len": cutoff_len,
        },
    )


def _tokenizer_batches(
    source: bytes | BinaryIO, system_prompt: str
) -> Iterator[list[tuple[int, list[dict[str, str]]]]]:
    batch: list[tuple[int, list[dict[str, str]]]] = []
    batch_chars = 0
    for row_index, line in enumerate(iter_jsonl_lines(source)):
        if not line.strip():
            continue
        row = json.loads(line)
        conversations = row.get("conversations") if isinstance(row, dict) else None
        messages = _messages(conversations, row_index)
        rendered = [{"role": "system", "content": system_prompt}, *messages]
        row_chars = sum(len(message["content"]) for message in rendered)
        if batch and (
            len(batch) >= _TOKENIZER_BATCH_ROWS
            or batch_chars + row_chars > _TOKENIZER_BATCH_CHARS
        ):
            yield batch
            batch = []
            batch_chars = 0
        batch.append((row_index, rendered))
        batch_chars += row_chars
    if batch:
        yield batch


def _trajectory_id(row_index: int) -> str:
    return f"openthoughts-{row_index:04d}"


def _messages(conversations: object, row_index: int) -> list[dict[str, str]]:
    if not isinstance(conversations, list) or not conversations:
        raise ValueError(f"OpenThoughts row {row_index} has no conversations")
    messages: list[dict[str, str]] = []
    assistant_targets: list[str] = []
    role_map = {
        "user": "user",
        "assistant": "assistant",
    }
    for message in conversations:
        if not isinstance(message, dict):
            raise ValueError(f"OpenThoughts row {row_index} has invalid message")
        role = role_map.get(message.get("from"))
        content = message.get("value")
        if role is None or not isinstance(content, str):
            raise ValueError(f"OpenThoughts row {row_index} has invalid role/content")
        messages.append({"role": role, "content": content})
        if role == "assistant":
            assistant_targets.append(content)
    if [message["role"] for message in messages] != ["user", "assistant"]:
        raise ValueError(
            f"OpenThoughts row {row_index} must contain exactly user -> assistant"
        )
    if len(assistant_targets) != 1:
        raise ValueError(
            f"OpenThoughts row {row_index} must have exactly one assistant target"
        )
    target = assistant_targets[0]
    if (
        not target.startswith("<think>")
        or target.count("<think>") != 1
        or target.count("</think>") != 1
        or not target.split("</think>", 1)[1].strip()
    ):
        raise ValueError(
            f"OpenThoughts row {row_index} violates the thinking target contract"
        )
    return messages


def _length_bin(token_count: int) -> str:
    if token_count <= 4_096:
        return "le_4096"
    if token_count <= 8_192:
        return "4097_8192"
    return "8193_16384"


def _write_jsonl_row(output: BytesIO, row: dict[str, Any]) -> None:
    output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    output.write(b"\n")
