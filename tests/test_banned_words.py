"""Test the house-style guard, including the self-flag allowlist."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "banned_words.py"


def _run(path: Path) -> int:
    return subprocess.run([sys.executable, str(TOOL), str(path)]).returncode


def test_flags_a_banned_word(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("This design is robust and modern.\n")
    assert _run(f) == 1


def test_flags_em_dash(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("A clean sentence — with an em-dash.\n")
    assert _run(f) == 1


def test_passes_clean_text(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("A clean sentence with no banned tokens.\n")
    assert _run(f) == 0


def test_allowlist_skips_self(tmp_path, monkeypatch):
    # The tool's own file path is allowlisted even though it holds the words.
    monkeypatch.chdir(ROOT)
    rc = subprocess.run([sys.executable, str(TOOL), "tools/banned_words.py"]).returncode
    assert rc == 0
