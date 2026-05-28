import pytest

pytest.importorskip("sentence_transformers")

from src.embeddings.embedding_model import load_embedding_model


def test_embedding_model_loads():
    model = load_embedding_model()
    vector = model.embed_query("retrieval augmented generation")
    assert isinstance(vector, list)
    assert len(vector) > 0
