"""`quorum-label` entry point: --generate writes worksheets, --import validates
them and writes the gold templates. Never calls a model."""

from __future__ import annotations

import argparse
import sys

from .generate import generate_worksheets
from .importer import import_worksheets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quorum-label",
        description="Contested-core labeling: worksheet generator and strict importer.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate",
        dest="do_generate",
        action="store_true",
        help="write one empty worksheet per contested question from the frozen snapshot",
    )
    group.add_argument(
        "--import",
        dest="do_import",
        action="store_true",
        help="validate every worksheet and, only if all are clean, write the gold templates",
    )
    args = parser.parse_args(argv)

    if args.do_generate:
        written, skipped = generate_worksheets()
        for path in written:
            print(f"wrote {path}")
        for path in skipped:
            print(f"skipped (exists) {path}")
        print(f"generated {len(written)} worksheets, skipped {len(skipped)} existing")
        return 0

    result = import_worksheets()
    if not result.ok:
        print("import failed; nothing written:", file=sys.stderr)
        for err in result.errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(
        f"import ok: wrote {result.golden_written} golden rows and "
        f"{result.adversarial_written} adversarial pairs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
