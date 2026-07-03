# Incident: live corpus database emptied during v1.1 work (2026-07-03)

## Summary
During the v1.1 gold-expansion session the live deploy corpus database
(`deploy-db-1`) went from 1000 documents to 0. The `live_spend` ledger was
untouched. The corpus was restored from the frozen snapshot the same session.

## Impact
The live app's retrieval for novel questions was degraded while the corpus was
empty. Committed-question replay was unaffected, and `/healthz` stayed green
because it checks database connectivity, not corpus row counts. The v1.1
`context_recall_at_10` recompute was briefly blocked; it was produced against a
throwaway database rather than by touching production a second time.

## Root cause
The DB-gated integration tests delete corpus rows in their fixtures and are
skipped when `DATABASE_URL` is unset, which is why `make check` never touches a
database. During failure triage the full test suite was run once with
`DATABASE_URL` exported to the live deploy database, to categorize DB-dependent
failures. That un-skipped the destructive fixtures. `test_snapshot_repro.py`'s
`clean_db` fixture runs `delete(Document)` with no filter, which truncated the
corpus (cascading to chunks and embeddings). The other two DB-gated files delete
only their own test snapshot id and did not contribute to the loss.

This was an operator error: a test suite should never be pointed at the
production database.

## Remediation
Restored `deploy-db-1` from `data/corpus_snapshot.jsonl` with
`quorum-ingest --from-snapshot` (deterministic, no network fetch, snapshot id
`2026-06-27-climate-v1` unchanged). Verified document, chunk, and embedding
counts, that `live_spend` was preserved, that `/healthz` is green, and that a
committed gold question still answers.

## Prevention (this PR)
`src/quorum/tests/db_guard.py` adds `guard_test_db`, called at the top of every
DB-gated destructive fixture. It skips the test when the target database already
holds documents, unless `QUORUM_TEST_DB=1` marks the database as a throwaway. A
fresh CI database (zero documents) still runs the tests; a populated database is
protected. Operationally: never set `DATABASE_URL` to production for a test run,
and set `QUORUM_TEST_DB=1` on the CI test database so the intent is explicit.
