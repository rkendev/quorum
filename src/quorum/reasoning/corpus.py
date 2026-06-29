"""Document-text lookup from the frozen corpus snapshot, keyed by source_id.

The component eval's extraction spot-check and the end-to-end path both need the
text of a source. The snapshot (data/corpus_snapshot.jsonl) holds title +
abstract per document and needs no database, so extraction can run from it
directly. source_id is ``{source}:{external_id}``, matching the rest of Quorum.
"""

from __future__ import annotations

import json

from ..label.paths import SNAPSHOT_PATH


def load_doc_texts() -> dict[str, str]:
    """source_id -> 'title. abstract' for every document in the snapshot."""
    texts: dict[str, str] = {}
    for line in SNAPSHOT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source_id = f"{row['source']}:{row['external_id']}"
        title = (row.get("title") or "").strip()
        abstract = (row.get("abstract") or "").strip()
        texts[source_id] = f"{title}. {abstract}".strip(". ").strip()
    return texts
