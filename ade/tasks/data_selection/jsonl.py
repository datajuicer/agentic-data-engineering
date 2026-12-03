"""Split UTF-8 selection artifacts on physical record boundaries."""

from collections.abc import Iterator
from io import BytesIO, TextIOWrapper


def iter_jsonl_lines(content: bytes) -> Iterator[str]:
    # Unicode separators such as U+2028 can appear inside JSON strings.
    with TextIOWrapper(BytesIO(content), encoding="utf-8", newline=None) as stream:
        yield from stream
