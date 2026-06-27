"""Shared paths and the dynamic loader for the eval fixture's Pydantic models.

The schema source of truth lives in examples/quorum_v1/models.py, outside the
quorum package. It is loaded by file path (the same way the snapshot test loads
it) so the templates this tooling writes validate against the exact models the
eval consumes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]

SNAPSHOT_PATH = ROOT / "data" / "corpus_snapshot.jsonl"
CORE_CANDIDATES_PATH = ROOT / "examples" / "quorum_v1" / "core_candidates.jsonl"
WORKSHEETS_DIR = ROOT / "labeling" / "worksheets"
FIXTURES_DIR = ROOT / "examples" / "quorum_v1" / "fixtures"
GOLDEN_TEMPLATE_PATH = FIXTURES_DIR / "golden_core_template.jsonl"
ADVERSARIAL_TEMPLATE_PATH = FIXTURES_DIR / "adversarial_core_template.jsonl"
MODELS_PATH = ROOT / "examples" / "quorum_v1" / "models.py"


def load_models() -> ModuleType:
    """Load examples/quorum_v1/models.py as a module by file path."""
    spec = importlib.util.spec_from_file_location("quorum_v1_models", MODELS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
