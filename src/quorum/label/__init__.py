"""Contested-core labeling tooling: scribe and validator, never a judge.

The generator turns the frozen snapshot plus the contested-core candidates into
readable YAML worksheets. The importer validates filled worksheets and writes the
gold templates. Neither calls a model and neither judges label content; they only
move text and validate structure, which keeps the gold set independent of the
product's Claude-based contradiction detector.
"""
