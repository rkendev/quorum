"""Deterministic, structure-aware chunking.

Split text into sentences, pack them into chunks of about 512 approximate tokens
with about 20% overlap, never splitting mid-sentence. Token count is approximated
as whitespace words times 1.3 (no tokenizer dependency, so chunk boundaries are
stable across machines). Short text (an abstract) yields a single chunk. Chunk ids
are sha1(f"{document_id}:{ordinal}") so a re-ingest reproduces them exactly.
"""

import hashlib
import re
from dataclasses import dataclass

TARGET_TOKENS = 512
OVERLAP_RATIO = 0.20
TOKENS_PER_WORD = 1.3

# Sentence boundary: end punctuation followed by whitespace. Deliberately simple
# and dependency-free so the split is identical everywhere.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkSpec:
    id: str
    ordinal: int
    text: str
    token_count: int


def approx_tokens(text: str) -> int:
    """Approximate token count: whitespace words times 1.3, rounded."""
    words = len(text.split())
    return int(round(words * TOKENS_PER_WORD))


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_RE.split(text.strip())]
    return [s for s in parts if s]


def chunk_id(document_id: int | str, ordinal: int) -> str:
    return hashlib.sha1(f"{document_id}:{ordinal}".encode()).hexdigest()


def _overlap_carry(sentences: list[str], target_overlap: int) -> list[str]:
    """Return the trailing sentences whose cumulative tokens reach the overlap."""
    carry: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        carry.insert(0, sentence)
        total += approx_tokens(sentence)
        if total >= target_overlap:
            break
    return carry


def chunk_document(document_id: int | str, text: str) -> list[ChunkSpec]:
    """Pack sentences into overlapping chunks. Deterministic for a given input."""
    text = (text or "").strip()
    if not text:
        return []

    sentences = split_sentences(text)
    if not sentences:
        return []

    target_overlap = int(round(TARGET_TOKENS * OVERLAP_RATIO))
    chunks: list[ChunkSpec] = []
    current: list[str] = []
    current_tokens = 0
    ordinal = 0

    def emit(sents: list[str]) -> None:
        nonlocal ordinal
        body = " ".join(sents)
        chunks.append(
            ChunkSpec(
                id=chunk_id(document_id, ordinal),
                ordinal=ordinal,
                text=body,
                token_count=approx_tokens(body),
            )
        )
        ordinal += 1

    for sentence in sentences:
        stoks = approx_tokens(sentence)
        # A single oversized sentence becomes its own chunk; we never split it.
        if current and current_tokens + stoks > TARGET_TOKENS:
            emit(current)
            carry = _overlap_carry(current, target_overlap)
            current = list(carry)
            current_tokens = sum(approx_tokens(s) for s in current)
        current.append(sentence)
        current_tokens += stoks

    if current:
        emit(current)

    return chunks
