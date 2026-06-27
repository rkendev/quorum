.PHONY: check lattice precommit
check:
	uv run ruff check .
	uv run pytest -q
lattice:
	uv run pytest tests/ -q
precommit:
	uv run pre-commit run --all-files
