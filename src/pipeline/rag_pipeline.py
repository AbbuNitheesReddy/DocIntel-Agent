from src.ingestion.pdf_loader import load_pdf
from src.preprocessing.text_chunker import chunk_documents as chunk_data
from src.embeddings.embedding_model import load_embedding_model as load_embedding
from src.vectorstore.chroma_store import get_vector_store, add_documents
from src.retrieval.retriever import get_retriever
from src.llm.llm_engine import load_llm


def build_pipeline(path: str):
    """Legacy helper retained for backward compatibility in tests."""
    docs = load_pdf(path)
    chunks = chunk_data(docs)
    embedding = load_embedding()
    db = get_vector_store(embedding)
    add_documents(db, chunks)
    retriever = get_retriever(db)
    llm = load_llm()
    return retriever, llm
