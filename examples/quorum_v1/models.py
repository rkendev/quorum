"""Pydantic v2 source of truth for the Quorum eval fixture."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Polarity = Literal["affirms", "denies", "qualifies"]
ContradictionLabel = Literal["contradicts", "agrees", "unrelated"]


class Claim(BaseModel):
    claim_id: str = Field(min_length=1)
    claim_text: str
    source_id: str = Field(min_length=1)
    polarity: Polarity
    span: Optional[list[int]] = None


class GoldenRow(BaseModel):
    question: str
    gold_sources: list[str]
    gold_claims: list[Claim]
    answer_gold_citations: list[str]
    expert_confidence_rank: list[str]
    expected_abstention: bool


class AdversarialPair(BaseModel):
    claim_a_id: str
    claim_b_id: str
    label: ContradictionLabel
