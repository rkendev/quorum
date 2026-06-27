"""Assert the Claude Code lattice artifacts are present and wired."""

import json
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_lattice_files_exist():
    assert (ROOT / "CLAUDE.md").is_file()
    assert (ROOT / ".claude/agents/citation-checker.md").is_file()
    assert (ROOT / ".claude/hooks/session_start.sh").is_file()
    assert (ROOT / ".claude/settings.json").is_file()


def test_hook_is_executable():
    mode = (ROOT / ".claude/hooks/session_start.sh").stat().st_mode
    assert mode & stat.S_IXUSR


def test_settings_wires_session_start():
    data = json.loads((ROOT / ".claude/settings.json").read_text())
    assert "SessionStart" in data.get("hooks", {})


def test_no_mcp_json_at_phase0():
    assert not (ROOT / ".mcp.json").exists()
