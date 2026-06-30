"""Download and cache the pinned embedding model at image build time.

The deployed container has to embed queries and run ``make load`` offline (no
Hugging Face fetch at request time), so the pinned BAAI/bge-base-en-v1.5 revision
is baked into the image during the Docker build. Run as a module:

    python -m quorum.ingest.bake_embedding_model

It loads the model at the pinned revision and encodes one short string so the
weights are fully materialized into HF_HOME inside the image layer.
"""

from __future__ import annotations

from .embeddings import MODEL_NAME, MODEL_REVISION, embed_texts


def main() -> int:
    vec = embed_texts(["quorum embedding model warmup"])[0]
    print(f"baked {MODEL_NAME}@{MODEL_REVISION[:12]} ({len(vec)} dims) into the image cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
