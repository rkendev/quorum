# ADR-0008: No .mcp.json at deploy (Phase 5b live answer)

Status: Accepted (2026-06-30)

Supersedes the "revisit at deploy" line in ADR-0007.

## Context
ADR-0007 declined a `.mcp.json` at Phase 5a and named the deploy of a live answer
endpoint as the scoping question that might justify one: a Phase 5b endpoint that
"needs database reads at request time rather than a committed snapshot" was listed
as a possible trigger. Phase 5b now ships that endpoint, so the question is due an
answer rather than another deferral.

## Decision
No `.mcp.json` at deploy. The live `/answer` path does read the database at
request time, but it does so as the application talking to its own Postgres
through the existing SQLAlchemy session, not as a model reaching a tool surface at
its own discretion:

- The pipeline stays single-agent and deterministic. Retrieval runs SQL the
  application issues (pgvector cosine plus Postgres full-text); claim extraction,
  contradiction detection, and generation are the same forced tool calls through
  the pinned `quorum.llm` client. The model never selects a tool or a query; the
  code does.
- The database read is internal infrastructure, not an external tool. The API and
  the pgvector instance are two apps on one private network. There is no
  third-party service, no live external fetch, and no agent-controlled action that
  an MCP server would mediate or sandbox.
- The durable spend ledger is another table in the same database, read and written
  by the application, so it adds no external surface either.

So the read-at-request-time condition from ADR-0007 is met in the narrow sense
(the app queries a database during a request) but not in the sense that motivated
the trigger (a model gaining a discretionary external-tool surface). The reason to
add an MCP server has not actually arrived.

The ADR-0006 fallback server (read-only Postgres MCP, least-privilege SELECT)
stays recorded in ADR-0006 and is not placed in `.mcp.json`.

## Consequences
The deployed system keeps a zero external-tool surface. CI and the gate stay
zero-dependency on any MCP server: they recompute from committed artifacts with no
key and no database. The corpus database is reachable only on the private Fly
network, not as a tool the model can call.

Revisit only on a genuine external-tool need, for example a model-driven action
against a third-party service, a live external corpus fetch at request time, or a
citation-checker that must read a live database instead of fixtures. A future
phase that adds any of those should record the decision as a new ADR rather than
reopen this one.
