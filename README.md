# Quorum

Confidence, not popularity. Quorum is a citation-grounded answer engine that ranks
answers by how strongly independent sources corroborate them and flags where they
disagree. A single viral post does not outrank a claim corroborated by four
independent reviews.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> R[Hybrid retrieval: dense + sparse, RRF, MMR]
    R --> C[Claim extraction: atomic, source-attributed]
    C --> X[Contradiction detection: pairwise entailment, source IDs kept]
    X --> S[Confidence scoring: code, agreement minus contradiction penalty]
    S --> G[Generation: cite inline, surface disagreement, abstain if low]
    G --> E[Eval harness: 4 metrics from stored outputs]
```

Scope: docs/SCOPE.md. Architecture: docs/ARCHITECTURE.md. Evaluation:
docs/EVALUATION.md. Decisions: docs/adr/.

## Claude Code lattice

This repo uses a minimum-viable agent lattice:
- CLAUDE.md: project conventions, stack choices, house style, citation rule.
- .claude/agents/citation-checker.md: one subagent that reviews citation grounding
  and source-ID integrity.
- .claude/hooks/session_start.sh: one SessionStart hook printing branch, dirty
  tree, the latest phase doc, and pointers to scope and conventions.
- .claude/settings.json: registers the hook.
- tools/banned_words.py + pre-commit: house-style guard (wide scope; the word list
  lives only in that file).
- tests/test_claude_lattice.py + make lattice: assert the lattice stays wired.

Phase 0 of this lattice landed at commit
790ae67d18a7c474cbbc93e6003158adac2b0b90 on 2026-06-27.

No-ghost-subagent rule: any subagent in .claude/agents/ must be invoked at least
once before the next release tag. Phase-out additions, added only when a named
trigger fires, are listed in docs/adr/ADR-0006.md (PostToolUse format hook, Stop
hook, /close command, eval-runner skill, a retrieval-reviewer subagent, a
per-layer CLAUDE.md hierarchy). No .mcp.json at Phase 0; the trigger and fallback
server are recorded in ADR-0006.

## Develop
```bash
uv sync --extra dev
make check      # ruff + package tests
make lattice    # lattice + house-style guard tests
uv run pre-commit run --all-files
```

## Corpus
The retrieval corpus is a committed frozen snapshot in data/corpus_snapshot.jsonl.
Materialize it into a database with no network call:
```bash
docker compose up -d db
make migrate
make load        # rebuild corpus from the frozen snapshot (idempotent)
```
`make ingest` is the refresh path: it re-fetches OpenAlex and arXiv and would
produce a new snapshot. See docs/EVALUATION.md for how the snapshot, manifest, and
hand-labels stay in lockstep.
