.PHONY: check lattice precommit migrate ingest load label-generate label-import
check:
	uv run ruff check .
	uv run pytest -q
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
