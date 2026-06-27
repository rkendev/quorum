# Quorum

Quorum is a citation-grounded answer engine that ranks answers by how strongly
independent sources corroborate them and flags where they disagree. v1 is a thin
vertical slice over a two-tier corpus, gated by deterministic eval.

## Authoritative scope
The locked scope and deferral list live in docs/SCOPE.md. The architecture lives
in docs/ARCHITECTURE.md. If anything here conflicts with those, those win.

## Stack choices (in session)
FastAPI + Postgres + pgvector + Claude API direct. Single Fly.io region. No
LangChain. Single-agent deterministic pipeline. uv for env, pytest for tests,
ruff for lint.

## House style
No em-dashes. No marketing-slop words. The enforced list is in tools/banned_words.py;
do not re-list the words anywhere else. Write in plain prose; think first, write
second.

## Citation rule
Cite Knowledge Base entry titles using exact text from INDEX.md. Mark aging claims
(model names, prices, versions) with [volatile: YYYY-MM-DD].

## MCP
No MCP server at Phase 0. .mcp.json is deferred per docs/adr/ADR-0006.md, which
records the trigger to add one and the documented fallback server.

## Cross-project Knowledge Base
Reference KB (read-only, outside this repo):
An internal knowledge base outside this repository (paths not included).
