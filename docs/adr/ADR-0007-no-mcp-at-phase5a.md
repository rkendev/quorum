# ADR-0007: No .mcp.json at Phase 5a (generation)

Status: Accepted (2026-06-30)

## Context
Phase 5a adds the generation surface: a citation-grounded answer step and a
code-driven abstention. ADR-0006 deferred `.mcp.json` at Phase 0 and named the
triggers that would justify adding one (the first external corpus source that
needs fetching, or the citation-checker needing live database reads instead of
fixtures). Adding generation is the kind of milestone where a tool surface is
sometimes reached for reflexively, so the restraint is worth recording rather
than left implicit.

## Decision
No `.mcp.json` this phase. The generation step calls the Claude API directly
through the existing pinned `quorum.llm` client and reads only committed
artifacts (the gold reasoned context, the Phase 2 retrieval output, the frozen
corpus snapshot). It introduces no external tool surface:

- The single-agent deterministic pipeline is unchanged. Generation is one more
  forced tool call through the same client, not an agent that reaches out to
  tools at its own discretion.
- No new external data source is fetched. Component generation is fed the gold
  reasoned context directly; the end-to-end demonstration reads the committed
  Phase 2 retrieval artifact. Neither needs a live fetch.
- The citation-checker subagent still reviews diffs and fixtures, not a live
  database, so its ADR-0006 trigger has not fired.

None of the ADR-0006 triggers fired, so the documented fallback server
(read-only Postgres MCP, least-privilege SELECT) stays recorded in ADR-0006 and
is not placed in `.mcp.json`.

## Consequences
The Phase 5a CI and gate paths stay zero-dependency on any MCP server: they
recompute from committed artifacts with no key and no database. Revisit only on a
genuine external-tool trigger as enumerated in ADR-0006, for example a live
answer endpoint (Phase 5b) that needs database reads at request time rather than
a committed snapshot. That is a 5b scoping question, not a 5a one.
