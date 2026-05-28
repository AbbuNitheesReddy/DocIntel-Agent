from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

from src.config.settings import get_settings


@lru_cache
def load_embedding_model() -> Embeddings:
    """Load sentence-transformers with normalized output vectors.

    Normalization is required for cosine-distance retrieval in Chroma.
    Without it, L2 distances explode and relevance scores become nonsensical
    (e.g. -11 to -24 instead of [0, 1]).
    """
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
