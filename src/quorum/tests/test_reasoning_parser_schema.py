"""Response-parser, cost, and claim-schema unit tests (no API, no DB).

The replay/offline tests do not exercise the client's parsing of a fresh API
response, so the parser is checked here against a hand-built response shape that
mirrors the Anthropic SDK (content is a list of blocks; the tool_use block
carries ``type``/``name``/``input``). Live parsing is exercised on the VPS run.
"""

import pytest

from quorum.llm.client import call_cost_usd, parse_tool_use
from quorum.label.paths import load_models


class _Block:
    """Stands in for an SDK content block (text or tool_use)."""

    def __init__(self, type, name=None, input=None):
        self.type = type
        self.name = name
        self.input = input


def test_parse_tool_use_finds_named_block():
    content = [
        _Block("text"),
        _Block("tool_use", "emit_verdict", {"verdict": "contradicts"}),
    ]
    assert parse_tool_use(content, "emit_verdict") == {"verdict": "contradicts"}


def test_parse_tool_use_against_real_sdk_block_shape():
    # Faithful to the installed SDK: a real ToolUseBlock in the content list.
    from anthropic.types import ToolUseBlock

    block = ToolUseBlock(
        id="toolu_1",
        name="emit_claims",
        input={"claims": [{"claim_text": "x", "polarity": "affirms"}]},
        type="tool_use",
    )
    parsed = parse_tool_use([block], "emit_claims")
    assert parsed["claims"][0]["polarity"] == "affirms"


def test_parse_tool_use_missing_block_raises():
    with pytest.raises(ValueError):
        parse_tool_use([_Block("text")], "emit_verdict")


def test_call_cost_uses_sonnet_rates():
    # 1000 input + 1000 output at $3 / $15 per 1M.
    cost = call_cost_usd(1000, 1000, "claude-sonnet-4-6")
    assert cost == pytest.approx(0.003 + 0.015)


def test_claim_schema_validation():
    models = load_models()
    good = models.Claim(claim_id="q:c1", claim_text="t", source_id="s", polarity="affirms")
    assert good.polarity == "affirms"
    with pytest.raises(Exception):
        models.Claim(claim_id="q:c1", claim_text="t", source_id="s", polarity="maybe")
    with pytest.raises(Exception):
        models.Claim(claim_id="", claim_text="t", source_id="s", polarity="affirms")
