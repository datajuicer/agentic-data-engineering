"""Split UTF-8 selection artifacts on physical record boundaries."""


def split_jsonl_lines(content: bytes) -> list[str]:
    text = content.decode("utf-8")
    # Unicode separators such as U+2028 can appear inside JSON strings.
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.split("\n")
