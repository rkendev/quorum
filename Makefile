.PHONY: check lattice precommit migrate ingest load label-generate label-import eval-retrieval sweep-mmr reason-probe reason-eval reason-score answer-probe answer answer-eval answer-score eval eval-gate serve judge-probe judge-labelsheet judge-train judge-run judge-score judge-agreement

# Faithfulness judge (v1.2). SCOPE/ITER/LABELS override the defaults, e.g.
#   make judge-probe SCOPE=train
#   make judge-train ITER=2
#   make judge-agreement LABELS=labeling/faithfulness_holdout_labelsheet.jsonl
SCOPE ?= holdout
ITER ?= 1
LABELS ?= labeling/faithfulness_holdout_labelsheet.jsonl
check:
	uv run ruff check .
	uv run pytest -q
serve:
	uv run uvicorn quorum.api.app:app --host 0.0.0.0 --port 8080
lattice:
	uv run pytest tests/ -q
precommit:
	uv run pre-commit run --all-files
migrate:
	uv run alembic upgrade head
ingest:
	uv run quorum-ingest
load:
	uv run quorum-ingest --from-snapshot data/corpus_snapshot.jsonl
label-generate:
	uv run quorum-label --generate
label-import:
	uv run quorum-label --import
eval-retrieval:
	uv run quorum-eval-retrieval
sweep-mmr:
	uv run quorum-sweep-mmr
reason-probe:
	uv run quorum-reason probe
reason-eval:
	uv run quorum-reason eval
reason-score:
	uv run quorum-reason score-only
answer-probe:
	uv run quorum-answer probe
answer:
	uv run quorum-answer ask
answer-eval:
	uv run quorum-answer run
answer-score:
	uv run quorum-answer score
eval:
	uv run quorum-eval report
eval-gate:
	uv run quorum-eval gate
judge-probe:
	uv run quorum-judge probe --scope $(SCOPE)
judge-labelsheet:
	uv run quorum-judge labelsheet --scope $(SCOPE)
judge-train:
	uv run quorum-judge run --scope train --iteration $(ITER)
judge-run:
	uv run quorum-judge run --scope holdout
judge-score:
	uv run quorum-judge score
judge-agreement:
	uv run quorum-judge agreement --labels $(LABELS)
