import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config.settings import get_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "docintel_documents_v2"
"""Collection name versioned so the migration to cosine-distance is automatic.

The original `docintel_documents` collection used L2 distance with unnormalized
embeddings, which made relevance scores meaningless. v2 forces cosine space and
expects normalized embeddings (set in src/embeddings/embedding_model.py).
"""


def get_vector_store(embedding: Embeddings) -> Chroma:
    settings = get_settings()
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=str(settings.chroma_persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    vector_store: Chroma,
    chunks: list[Document],
) -> int:
    if not chunks:
        return 0

    vector_store.add_documents(chunks)
    return len(chunks)
