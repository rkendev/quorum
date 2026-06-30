# ADR-0009: Self-host the v1 deploy on the VPS

Status: Accepted (2026-06-30)

Supersedes the "Fly.io" deploy default in the Stack Choices for v1. The Fly assets
themselves are retained, not deleted (see Decision).

## Context
Phase 5b ships the live `/answer` endpoint with the same image whether it runs on
Fly or on a self-hosted host: a FastAPI app plus a pgvector Postgres, with the
durable spend cap and rate limit as the budget guards. The Stack Choices named a
single Fly.io region as the deploy target. That choice carries a small but
recurring infrastructure cost (two machines plus a volume) for what is, at v1, a
public demo of a vertical slice.

A VPS is already running and already fronts other demos with nginx on :80/:443.
Putting Quorum behind that same proxy adds no new recurring cost: the marginal
infrastructure spend is $0 because the host is already paid for and running.

## Decision
v1 deploys self-hosted on the VPS via `deploy/docker-compose.prod.yml`: a
`pgvector/pgvector:pg16` database on a named volume and the API built from
`deploy/Dockerfile`, both on an internal compose network. Only the API is
published, and only to `127.0.0.1:8080`; the host's existing Caddy terminates TLS
at a sslip.io host and reverse-proxies to it (`deploy/Caddyfile`, Caddy auto-TLS
via Let's Encrypt). The pgvector container is never published to a public
interface. (`deploy/nginx/quorum.conf` is retained as the equivalent template for
an nginx-fronted host; the front actually used on this VPS is Caddy.)

The Fly assets stay as the documented cloud-later path. `deploy/fly.api.toml`,
`deploy/fly.pgvector.toml`, and `deploy/Dockerfile` are retained unchanged. The
app image is identical on both targets, so moving to a managed platform later is a
configuration change, not a rewrite. The Fly section of the RUNBOOK is kept below
the VPS section and marked as the alternative.

Secrets stay in a VPS-local `.env` (gitignored, never committed), the same names
`.env.example` already documents. `QUORUM_SPEND_CAP_USD` is required in that
`.env`; it is the whole public-demo budget.

## Trigger to move to the managed platform
Revisit and switch to Fly (or another managed host) when any of these arrives:

- an uptime/SLA need the single VPS cannot underwrite,
- managed backups become a requirement,
- the deployment is handed to an employer or client, or
- traffic outgrows the VPS.

A move under any of these is a config change against the retained Fly assets,
recorded as a follow-up note, not a new build.

## Consequences
Recurring infrastructure cost for v1 is $0 beyond the already-running VPS; the only
spend is the capped live API. The app code, the confidence formula, generate-v2,
and the eval gate are unchanged by this decision: it is a deploy-target choice
only. CI and the gate stay zero-dependency on either target. The cloud-later path
remains a tested, committed option rather than something to rebuild.
