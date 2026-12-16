"""Shared sentence-embedding helper (all-MiniLM-L6-v2, run locally, free, no API key)."""
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
_MODEL = None


def get_model():
    """Load (once) the sentence-transformers model; it is downloaded from the public hub on first use."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL


def embed(texts, batch_size=64):
    """Encode a list of strings into a float32 matrix of shape (n, 384)."""
    if isinstance(texts, str):
        texts = [texts]
    arr = get_model().encode(list(texts), batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
    arr = np.asarray(arr, dtype=np.float32)
    assert arr.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {arr.shape[1]}"
    return arr
