"""Local CPU embeddings via sentence-transformers, pinned by revision.

BAAI/bge-base-en-v1.5 (768-dim) loaded at a fixed git revision so the vectors are
reproducible. The model and revision are recorded on every embedding row. The
model is loaded lazily and cached, so importing this module costs nothing until
the first encode call.
"""

from functools import lru_cache

MODEL_NAME = "BAAI/bge-base-en-v1.5"
# [volatile: 2026-06-27, confirm against the current MTEB leaderboard before
# re-pinning] main-branch commit of BAAI/bge-base-en-v1.5 on Hugging Face.
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
EMBEDDING_DIM = 768


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Encode texts to normalized 768-dim vectors. Empty input returns []."""
    if not texts:
        return []
    model = _load_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]
