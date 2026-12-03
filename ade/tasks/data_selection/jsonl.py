"""Split UTF-8 selection artifacts on physical record boundaries."""

from collections.abc import Iterator
from io import BytesIO, TextIOWrapper
from typing import BinaryIO


def iter_jsonl_lines(content: bytes | BinaryIO) -> Iterator[str]:
    # Unicode separators such as U+2028 can appear inside JSON strings.
    source = BytesIO(content) if isinstance(content, bytes) else content
    with TextIOWrapper(source, encoding="utf-8", newline=None) as stream:
        yield from stream
