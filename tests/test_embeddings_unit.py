import os
import pytest


@pytest.mark.asyncio
async def test_embedding_store_imports():
    # Ensure embedding module imports and class can be constructed lazily
    from src.embedding import EmbeddingStore

    store = EmbeddingStore(model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    assert store is not None

