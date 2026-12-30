"""Engine-owned object storage."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any


class FileEngineObjectStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def exists(self, uri: str) -> bool:
        return self._resolve(uri).is_file()

    def read_json(self, uri: str) -> dict[str, Any]:
        payload = json.loads(self.read_bytes(uri))
        if not isinstance(payload, dict):
            raise ValueError(f"Engine object must be a JSON object: {uri}")
        return payload

    def read_bytes(self, uri: str) -> bytes:
        return self.path_for(uri).read_bytes()

    def path_for(self, uri: str) -> Path:
        target = self._resolve(uri)
        if not target.is_file():
            raise FileNotFoundError(f"Engine object does not exist: {uri}")
        return target

    def write_json(self, uri: str, payload: dict[str, Any] | list[Any]) -> str:
        return self.write_bytes(uri, _json_bytes(payload))

    def write_bytes(self, uri: str, content: bytes) -> str:
        _publish(self._resolve(uri), content, overwrite=True)
        return uri

    def put_json(self, uri: str, payload: dict[str, Any] | list[Any]) -> str:
        self._put(uri, _json_bytes(payload), json_payload=payload)
        return uri

    def put_json_with_digest(self, uri: str, payload: dict[str, Any] | list[Any]) -> str:
        """Publish immutable JSON and hash the exact bytes accepted by the put."""
        content = self._put(uri, _json_bytes(payload), json_payload=payload)
        return hashlib.sha256(content).hexdigest()

    def put_bytes(self, uri: str, content: bytes) -> str:
        self._put(uri, content)
        return uri

    def _put(
        self,
        uri: str,
        content: bytes,
        *,
        json_payload: dict[str, Any] | list[Any] | None = None,
    ) -> bytes:
        target = self._resolve(uri)
        try:
            existing = _matching_bytes(target, content, json_payload)
        except FileNotFoundError:
            try:
                _publish(target, content, overwrite=False)
            except FileExistsError:
                existing = _matching_bytes(target, content, json_payload)
            else:
                return content
        if existing is None:
            raise ValueError(f"Engine object is immutable: {uri}")
        return existing

    def _resolve(self, uri: str) -> Path:
        prefix = "engine://"
        if not uri.startswith(prefix):
            raise ValueError(f"unsupported Engine object URI: {uri}")
        relative = PurePosixPath(uri.removeprefix(prefix))
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError(f"unsafe Engine object URI: {uri}")
        target = self.root.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError(f"Engine object URI escapes root: {uri}")
        return target


def _json_bytes(payload: dict[str, Any] | list[Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _matching_bytes(
    target: Path,
    content: bytes,
    json_payload: dict[str, Any] | list[Any] | None,
) -> bytes | None:
    chunk_size = 1 << 20
    with target.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size == len(content):
            for start in range(0, len(content), chunk_size):
                expected = content[start : start + chunk_size]
                if stream.read(len(expected)) != expected:
                    break
            else:
                if not stream.read(1):
                    return content
        if json_payload is None:
            return None
        stream.seek(0)
        existing = stream.read()
        return existing if _json_bytes(json.loads(existing)) == content else None


def _publish(target: Path, content: bytes, *, overwrite: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            # Publish complete bytes without replacing a concurrent writer's object.
            os.link(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
