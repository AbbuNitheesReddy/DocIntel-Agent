from langchain_core.documents import Document

from src.preprocessing.text_chunker import chunk_documents


def test_chunk_documents_splits_text():
    docs = [
        Document(page_content="Section one. " * 200, metadata={"page": 1}),
        Document(page_content="Section two. " * 200, metadata={"page": 2}),
    ]
    chunks = chunk_documents(docs)
    assert len(chunks) > len(docs)
    assert all(chunk.page_content for chunk in chunks)
