"""Tiny claim factory for the reasoning unit tests (no API, no DB)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Claim:
    claim_id: str
    source_id: str
    claim_text: str = "text"
    polarity: str = "affirms"


def claim(claim_id: str, source_id: str, text: str = "text") -> _Claim:
    return _Claim(claim_id=claim_id, source_id=source_id, claim_text=text)
