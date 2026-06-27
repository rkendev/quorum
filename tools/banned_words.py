"""House-style guard. Single source of truth for the banned word list.

Usage: python tools/banned_words.py <file> [<file> ...]
Exit 1 if any scoped file contains a banned token or an em-dash. The two
self-referential files below are skipped because they hold the list as data.
"""

import sys
from pathlib import Path

BANNED = [
    "robust",
    "leverage",
    "seamless",
    "holistic",
    "delve",
    "foster",
    "in order to",
    "it's worth noting",
]
EM_DASH = "—"
EN_DASH = "–"

ALLOWLIST = {
    "tools/banned_words.py",
    "tests/test_banned_words.py",
}


def scan_file(path: str) -> list[str]:
    rel = Path(path).as_posix()
    if rel in ALLOWLIST:
        return []
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    low = text.lower()
    hits = [w for w in BANNED if w in low]
    if EM_DASH in text:
        hits.append("em-dash")
    if EN_DASH in text:
        hits.append("en-dash")
    return hits


def main(argv: list[str]) -> int:
    failed = False
    for path in argv:
        for hit in scan_file(path):
            print(f"{path}: banned token: {hit}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
