"""Zero-API guard: the judge scoring and replay paths make no live Anthropic call.

CI has no Anthropic key; the judge scoring path recomputes from the committed
artifact and the replay path reads verdicts by cache key. This test makes any
attempt to construct an Anthropic client fail, then exercises both paths to prove
they never touch the network. Mirrors test_reasoning_no_api_guard.
"""

import pytest

from quorum.judge.faithfulness import (
    JUDGE_PROMPT_VERSION,
    judge_assertion,
    judge_cache_key,
)
from quorum.judge.score import score_faithfulness
from quorum.llm.client import LLMClient


@pytest.fixture
def anthropic_calls_explode(monkeypatch):
    import anthropic

    def _boom(*args, **kwargs):
        raise AssertionError("live Anthropic client constructed in a no-API path")

    monkeypatch.setattr(anthropic, "Anthropic", _boom)


def test_score_path_constructs_no_client(anthropic_calls_explode):
    artifact = {
        "model": "claude-haiku-4-5",
        "prompt_version": "judge-v1",
        "questions": {"q": {"abstained": False, "assertions": [{"verdict": "supported"}]}},
    }
    scored = score_faithfulness(artifact)
    assert scored["faithfulness"] == 1.0


def test_replay_judge_path_constructs_no_client(anthropic_calls_explode):
    doc_texts = {"openalex:W1": "Solar LCOE fell below fossil generation by 2020."}
    text = "Solar power is now cheaper than fossil generation."
    key = judge_cache_key("solar", 0, text, ["openalex:W1"], doc_texts, JUDGE_PROMPT_VERSION)
    client = LLMClient(
        replay={key: {"verdict": "supported", "supporting_quote": "Solar LCOE fell"}},
        prompt_version=JUDGE_PROMPT_VERSION,
    )
    verdict = judge_assertion(
        question_key="solar",
        assertion_index=0,
        assertion_text=text,
        source_ids=["openalex:W1"],
        doc_texts=doc_texts,
        client=client,
    )
    assert verdict.verdict == "supported"
    assert verdict.token_usage["replayed"] is True
