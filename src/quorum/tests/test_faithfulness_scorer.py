"""The faithfulness scorer recomputes strictly and bit-stably from an artifact."""

import json

from quorum.judge.score import score_faithfulness

# A hand-built artifact: two answered questions and one abstention. Question qa
# has one of each verdict; qb is fully supported; qc abstained (no assertions).
FIXTURE = {
    "model": "claude-haiku-4-5",
    "prompt_version": "judge-v1",
    "scope": "holdout",
    "questions": {
        "qa": {
            "abstained": False,
            "assertions": [
                {"verdict": "supported"},
                {"verdict": "partially_supported"},
                {"verdict": "not_supported"},
            ],
        },
        "qb": {
            "abstained": False,
            "assertions": [{"verdict": "supported"}, {"verdict": "supported"}],
        },
        "qc": {"abstained": True},
    },
}


def test_strict_scoring_counts_partial_against():
    scored = score_faithfulness(FIXTURE)
    # 3 supported out of 5 total assertions over the two answered questions.
    assert scored["assertions"] == 5
    assert scored["supported"] == 3
    assert scored["faithfulness"] == 3 / 5
    # partially_supported does NOT count toward faithfulness; it is reported apart.
    assert scored["partial_rate"] == 1 / 5
    assert scored["not_supported_rate"] == 1 / 5


def test_per_question_and_mean_assembly():
    scored = score_faithfulness(FIXTURE)
    assert scored["answered_questions"] == 2
    assert scored["abstained_questions"] == 1
    assert scored["per_question"]["qa"]["faithfulness"] == 1 / 3
    assert scored["per_question"]["qb"]["faithfulness"] == 1.0
    assert scored["per_question"]["qc"] == {"abstained": True}
    # macro mean over the two answered questions: (1/3 + 1) / 2.
    assert scored["mean_per_question"] == (1 / 3 + 1.0) / 2


def test_recompute_is_bit_stable():
    a = json.dumps(score_faithfulness(FIXTURE), sort_keys=True)
    b = json.dumps(score_faithfulness(FIXTURE), sort_keys=True)
    assert a == b


def test_all_abstaining_reads_as_one_over_zero():
    artifact = {"questions": {"q1": {"abstained": True}, "q2": {"abstained": True}}}
    scored = score_faithfulness(artifact)
    assert scored["assertions"] == 0
    assert scored["faithfulness"] == 1.0
    assert scored["answered_questions"] == 0
