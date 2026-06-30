# Quorum deploy RUNBOOK (Phase 5b)

The deploy is a gated manual step run after the Phase 5b PR merges. It spends
real money (a small recurring Fly infrastructure cost plus the capped live API),
so it is not run from the build task and not run in CI. This RUNBOOK is the
checklist for setting secrets, seeding the corpus, deploying both apps, verifying
the live endpoint, and rolling back.

Two Fly apps, single region (`iad`):

- `quorum-pgvector`: Postgres 16 with pgvector on a persistent volume
  (`deploy/fly.pgvector.toml`). Holds the corpus and the durable `live_spend`
  ledger.
- `quorum-api`: the FastAPI app serving `/answer` and `/healthz`
  (`deploy/Dockerfile`, `deploy/fly.api.toml`). The pinned embedding model is
  baked into the image, so query embedding and `make load` run offline.

All commands run from the repository root.

## 1. One-time setup

Create the apps and the storage volume once:

```bash
fly apps create quorum-pgvector
fly apps create quorum-api
fly volumes create pgdata --size 3 --region iad -a quorum-pgvector
```

## 2. Secrets (never committed)

Secrets are set with `fly secrets set` and live only in Fly. `.env.example`
carries names only. Do not echo a real secret into a committed file or a log.

```bash
# Database password on the pgvector app.
fly secrets set POSTGRES_PASSWORD=<db-password> -a quorum-pgvector

# API app: the Claude key and the full database URL (internal Fly address).
fly secrets set ANTHROPIC_API_KEY=<claude-key> -a quorum-api
fly secrets set \
  DATABASE_URL="postgresql+psycopg://quorum:<db-password>@quorum-pgvector.internal:5432/quorum" \
  -a quorum-api
```

The spend cap and the rate limit are non-secret env values in
`deploy/fly.api.toml` (`QUORUM_SPEND_CAP_USD`, `QUORUM_RATE_LIMIT_PER_MIN`) and
can be changed there or overridden with `fly secrets set` if a private value is
wanted.

## 3. Deploy the database, then the API

```bash
fly deploy -c deploy/fly.pgvector.toml      # Postgres + pgvector
fly deploy -c deploy/fly.api.toml           # FastAPI image
```

## 4. Migrate and seed the corpus (one-time)

Apply the schema (the corpus tables plus the `live_spend` ledger), then load the
corpus from the committed snapshot. `make load` rebuilds chunks, embeddings, and
indexes from the frozen `data/corpus_snapshot.jsonl` with the baked embedding
revision and no network call, and it is idempotent.

Run these against the deployed database, for example through a one-off machine on
the API app (it has the snapshot, the migrations, and the baked model):

```bash
fly ssh console -a quorum-api -C "uv run alembic upgrade head"
fly ssh console -a quorum-api -C "uv run quorum-ingest --from-snapshot data/corpus_snapshot.jsonl"
```

(`make migrate` and `make load` are the local equivalents; the SSH form runs the
same commands inside the deployed container.)

## 5. Live verification checklist

```bash
API=https://quorum-api.fly.dev

# 5.1 Health: db reachable, key present, live path enabled, budget remaining.
curl -s $API/healthz | jq
#   expect: "db": true, "api_key": true, "live_enabled": true,
#           "spend_cap_usd": 5.0, "remaining_budget_usd": > 0

# 5.2 Gold replay, answered (source: replay, cited, costs nothing).
curl -s $API/answer -H 'content-type: application/json' \
  -d '{"question":"Is carbon capture and storage cost-effective at scale?"}' | jq '.source, .abstained, (.assertions | length)'
#   expect: "replay", false, > 0

# 5.3 Gold replay, abstention (the carbon-tax single-source case abstains).
curl -s $API/answer -H 'content-type: application/json' \
  -d '{"question":"Does a carbon tax measurably reduce emissions?"}' | jq '.source, .abstained'
#   expect: "replay", true

# 5.4 Novel question that abstains on the retrieval ceiling (no fabricated answer).
curl -s $API/answer -H 'content-type: application/json' \
  -d '{"question":"What is the cheapest way to store hydrogen for seasonal grid balancing?"}' | jq '.source, .abstained, .abstain_reason'
#   expect: "live", and either an abstention with "insufficient grounded evidence"
#           or a grounded "live" answer, never a 500

# 5.5 One novel live call within cap, then confirm the durable total moved.
curl -s $API/healthz | jq '.spend_total_usd, .remaining_budget_usd'
#   expect: spend_total_usd increased by the live call cost; remaining still > 0
```

Record the verification output (the five responses above) and send it back as the
deploy confirmation.

## 6. Spend cap and rate limit behavior

- The cumulative live spend is persisted in the `live_spend` table. A restart or
  redeploy re-reads the total, so the budget is not reset. Once the running total
  plus the next call's worst case would exceed `QUORUM_SPEND_CAP_USD`, the live
  path is disabled and novel questions return "demo budget reached". Gold replay
  stays free.
- The per-IP rate limit (`QUORUM_RATE_LIMIT_PER_MIN`) returns HTTP 429 once a
  single client exceeds the per-minute count. It is per-machine and in-process.

## 7. Rollback

```bash
# Roll the API app back to the previous release.
fly releases -a quorum-api
fly deploy -c deploy/fly.api.toml --image <previous-image-ref>
# or:
fly apps restart quorum-api
```

The corpus and the spend ledger live on the pgvector volume and are unaffected by
an API rollback. To reset the demo budget deliberately, truncate `live_spend`:

```bash
fly ssh console -a quorum-pgvector -C "psql -U quorum -d quorum -c 'TRUNCATE live_spend'"
```

To take the deployment down, scale the API to zero machines or `fly apps destroy`
both apps (the volume is removed with the pgvector app).

## 8. Cost note

The recurring cost is the two small Fly machines plus the volume. The live API
cost is bounded by `QUORUM_SPEND_CAP_USD` (the durable cumulative cap) and the
per-call `max_tokens` ceiling. The one-time generate-v2 regeneration during the
build spent about seven cents; every recompute after that is zero cost. Gold
replay is always free.
