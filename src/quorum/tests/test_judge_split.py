"""No-DB lockstep guard for the sealed judge corpus split (eval/judge_split.json).

The split is a v1.1 sidecar sealed for the v1.2 faithfulness judge. This test holds
it in lockstep with the gold set: every question id appears exactly once, the ids
match the labeling worksheets and the golden template with no orphans, each split
row's tier is the true tier, the 40/60 proportions hold, and every tier appears in
both the train and holdout halves. The fixture schema is not touched by the split.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPLIT = ROOT / "eval" / "judge_split.json"
WORKSHEETS = ROOT / "labeling" / "worksheets"
NEW_QUESTIONS = ROOT / "labeling" / "new_questions_v1_1.yaml"
GOLDEN = ROOT / "examples" / "quorum_v1" / "fixtures" / "golden_core_template.jsonl"

# The five Phase 1 questions keep their original construction and tier.
PHASE1 = {
    "carbon_tax_effectiveness",
    "ccs_cost_effectiveness",
    "ev_lifecycle_emissions",
    "nuclear_decarbonization",
    "renewable_grid_reliability",
}
TIERS = ("phase1", "contested", "abstention", "rank_probe")


def _split() -> dict:
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def _canonical_tiers() -> dict[str, str]:
    tiers = {qid: "phase1" for qid in PHASE1}
    for q in yaml.safe_load(NEW_QUESTIONS.read_text(encoding="utf-8")):
        tiers[q["id"]] = q["tier"]
    return tiers


def _worksheet_ids() -> set[str]:
    return {p.stem for p in WORKSHEETS.glob("*.yaml")}


def _worksheet_question_to_id() -> dict[str, str]:
    out = {}
    for p in WORKSHEETS.glob("*.yaml"):
        out[yaml.safe_load(p.read_text(encoding="utf-8"))["question"]] = p.stem
    return out


def test_split_ids_match_worksheets_exactly_once():
    splits = _split()["splits"]
    ids = list(splits)
    assert len(ids) == len(set(ids)), "duplicate question id in the split"
    assert set(ids) == _worksheet_ids(), "split ids and worksheet ids disagree"


def test_split_tier_is_the_true_tier():
    canonical = _canonical_tiers()
    for qid, row in _split()["splits"].items():
        assert row["tier"] == canonical[qid], f"{qid}: split tier != true tier"


def test_split_values_and_proportions():
    splits = _split()["splits"]
    assert all(r["split"] in {"train", "holdout"} for r in splits.values())
    train = sum(1 for r in splits.values() if r["split"] == "train")
    holdout = len(splits) - train
    # 40 percent train / 60 percent holdout over 25 questions.
    assert (train, holdout) == (10, 15), (train, holdout)


def test_every_tier_in_both_halves():
    splits = _split()["splits"]
    for tier in TIERS:
        halves = {r["split"] for r in splits.values() if r["tier"] == tier}
        assert halves == {"train", "holdout"}, f"tier {tier} missing a half: {halves}"


def test_no_orphan_golden_rows():
    """Every golden template row maps to a question id that is in the split."""
    splits = set(_split()["splits"])
    q_to_id = _worksheet_question_to_id()
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["gold_claims"]:
            qid = row["gold_claims"][0]["claim_id"].split(":")[0]
        else:
            qid = q_to_id[row["question"]]  # abstention row: match by question text
        assert qid in splits, f"golden row for {qid} is not in the judge split"
