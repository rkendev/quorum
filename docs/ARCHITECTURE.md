# Quorum v1 - Architecture

Single FastAPI service, single Postgres datastore with pgvector, Claude API direct,
single-agent deterministic pipeline.

```mermaid
flowchart TD
    Q[Question] --> R[Hybrid retrieval: dense + sparse, RRF, MMR]
    R --> C[Claim extraction: atomic, source-attributed]
    C --> X[Contradiction detection: pairwise entailment, source IDs kept]
    X --> S[Confidence scoring: code, agreement minus contradiction penalty]
    S --> G[Generation: cite inline, surface disagreement, abstain if low]
    G --> E[Eval harness: 4 metrics from stored outputs]
```

## Components
- Index build: structure-aware chunking, dense embeddings into pgvector, Postgres
  full-text index.
- Retriever, claim extractor, contradiction detector, confidence scorer,
  generator, eval harness: one submodule each under src/quorum/.

## Stack
FastAPI + Postgres + pgvector + Claude API direct, single Fly.io region. No
LangChain, no LangGraph in v1.
