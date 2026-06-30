"""generate-v2 house style: prompt sources the ban list from one file, and the
regenerated committed answer text is house-clean.
"""

from __future__ import annotations

import json

from quorum.generate import answer as answer_mod
from quorum.generate.house_style import _load_banned, house_style_instruction
from quorum.generate.score import GENERATION_ARTIFACT


def test_prompt_version_is_v2():
    assert answer_mod.GENERATE_PROMPT_VERSION == "generate-v2"


def test_house_style_instruction_uses_single_source_list():
    mod = _load_banned()
    instr = house_style_instruction()
    for word in mod.BANNED:
        assert word in instr, f"house-style instruction missing banned token {word!r}"
    assert mod.EM_DASH in instr
    assert mod.EN_DASH in instr


def test_system_prompt_appends_house_style():
    system = answer_mod._system_prompt()
    assert "House style" in system
    # The base grounding rules are still present (style does not replace them).
    assert "grounded in one or more of the supplied" in system


def test_committed_answer_text_is_house_clean():
    # Every assertion in the regenerated artifact is free of em-dashes, en-dashes,
    # and banned tokens. This is the answer-surface house-style check.
    mod = _load_banned()
    artifact = json.loads(GENERATION_ARTIFACT.read_text(encoding="utf-8"))
    texts: list[str] = []
    for section in ("component", "end_to_end"):
        for ans in artifact.get(section, {}).values():
            for assertion in ans.get("assertions", []):
                texts.append(assertion["text"])
    assert texts, "no assertions to check"
    blob = " ".join(texts)
    low = blob.lower()
    for word in mod.BANNED:
        assert word not in low, f"banned token {word!r} present in answer text"
    assert mod.EM_DASH not in blob
    assert mod.EN_DASH not in blob
