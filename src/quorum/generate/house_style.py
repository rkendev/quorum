"""House-style instruction for the generation prompt, sourced from one place.

CLAUDE.md keeps the banned-word list in exactly one file (tools/banned_words.py)
and forbids re-listing it. The generate-v2 prompt has to tell the model the same
constraint the pre-commit guard enforces, so rather than copy the list into the
prompt (and into this source file), the list is loaded from tools/banned_words.py
at call time and folded into the instruction. The single source of truth stays
single; this module only reads it.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from types import ModuleType

from ..label.paths import ROOT

BANNED_WORDS_PATH = ROOT / "tools" / "banned_words.py"


@lru_cache(maxsize=1)
def _load_banned() -> ModuleType:
    """Load tools/banned_words.py by file path (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("quorum_banned_words", BANNED_WORDS_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load banned-word list from {BANNED_WORDS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def house_style_instruction() -> str:
    """The house-style line appended to the generation system prompt.

    Reads the banned tokens and the dash characters from tools/banned_words.py so
    the prompt and the guard never drift, and the list lives in one file only.
    """
    mod = _load_banned()
    words = ", ".join(repr(w) for w in mod.BANNED)
    return (
        "House style for the answer text (mandatory):\n"
        f"- Do not use the dash characters {mod.EM_DASH!r} or {mod.EN_DASH!r}. "
        "Use a period, a comma, a semicolon, or the word 'and' instead.\n"
        f"- These words and phrases are forbidden and must not appear anywhere in any "
        f"assertion, not even as a substring or a quoted term: {words}.\n"
        "  This holds even when a supplied claim or its source uses the word: "
        "paraphrase it away (for example write 'resilient', 'well-posed', or 'strong' "
        "instead of the forbidden adjective). Re-read every assertion and remove any "
        "forbidden token before emitting it.\n"
        "Satisfy these constraints while keeping every assertion grounded in its "
        "supplied source_ids. Style must never override grounding: do not drop or "
        "invent a citation to satisfy the style rule."
    )
