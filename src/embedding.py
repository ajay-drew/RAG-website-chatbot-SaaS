from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple, Union

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .crawler import crawl


class EmbeddingStore:
    """FAISS-based embedding storage with sentence-transformers."""
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_type: str = "flat_l2",
        dimension: int = 384  # all-MiniLM-L6-v2 dimension
    ):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = dimension
        self.index_type = index_type
        self.index: Optional[faiss.Index] = None
        self.metadata_store: List[Dict] = []
        self._is_trained = False
    
    def _create_index(self) -> faiss.Index:
        """Create FAISS index based on type."""
        if self.index_type == "flat_l2":
            return faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "flat_ip":
            return faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "ivf_flat":
            # IVF with 100 clusters
            quantizer = faiss.IndexFlatL2(self.dimension)
            return faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts using sentence-transformers."""
        return self.model.encode(texts, convert_to_numpy=True)
    
    def add_chunks(self, chunks: List[Dict]) -> None:
        """Add text chunks to the FAISS index."""
        if not chunks:
            return
        
        # Extract texts and metadata (include text within metadata for retrieval)
        texts = [chunk["text"] for chunk in chunks]
        metadata = []
        for chunk in chunks:
            meta = dict(chunk.get("metadata", {}))
            meta["text"] = chunk.get("text", "")
            metadata.append(meta)
        
        # Embed texts
        embeddings = self.embed_texts(texts)
        
        # Initialize index if first batch
        if self.index is None:
            self.index = self._create_index()
            self._is_trained = False
        
        # Train index if needed (for IVF)
        if not self._is_trained and self.index_type.startswith("ivf"):
            if len(embeddings) >= 100:  # Need enough data for IVF
                self.index.train(embeddings)
                self._is_trained = True
            else:
                # Fallback to flat index for small datasets
                self.index = faiss.IndexFlatL2(self.dimension)
                self.index_type = "flat_l2"
        
        # Add embeddings to index
        self.index.add(embeddings)
        
        # Store metadata
        self.metadata_store.extend(metadata)
    
    def search(
        self, 
        query_text: str, 
        k: int = 5
    ) -> List[Tuple[Dict, float]]:
        """Search for similar chunks using query text."""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Embed query
        query_embedding = self.embed_texts([query_text])
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Return results with metadata and scores
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata_store):
                metadata = self.metadata_store[idx]
                # Convert distance to similarity score (lower distance = higher similarity)
                similarity = 1.0 / (1.0 + dist) if dist > 0 else 1.0
                results.append((metadata, similarity))
        
        return results
    
    def save_index(self, filepath: str) -> None:
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save")
        
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.faiss")
        
        # Save metadata
        with open(f"{filepath}.metadata", "wb") as f:
            pickle.dump(self.metadata_store, f)
        
        # Save config
        config = {
            "model_name": self.model_name,
            "index_type": self.index_type,
            "dimension": self.dimension,
            "is_trained": self._is_trained
        }
        with open(f"{filepath}.config", "wb") as f:
            pickle.dump(config, f)
    
    def load_index(self, filepath: str) -> None:
        """Load FAISS index and metadata from disk."""
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.faiss")
        
        # Load metadata
        with open(f"{filepath}.metadata", "rb") as f:
            self.metadata_store = pickle.load(f)
        
        # Load config
        with open(f"{filepath}.config", "rb") as f:
            config = pickle.load(f)
            self.model_name = config["model_name"]
            self.index_type = config["index_type"]
            self.dimension = config["dimension"]
            self._is_trained = config["is_trained"]
        
        # Reinitialize model
        self.model = SentenceTransformer(self.model_name)
    
    def get_stats(self) -> Dict:
        """Get statistics about the index."""
        if self.index is None:
            return {"total_chunks": 0, "dimension": self.dimension, "index_type": self.index_type}
        
        return {
            "total_chunks": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self._is_trained
        }


def process_urls_to_embeddings(
    urls: List[str], 
    user_id: str = "default",
    max_depth: int = 3,
    max_pages: int = 50,
    index_type: str = "flat_l2"
) -> EmbeddingStore:
    """Crawl URLs and create embeddings store."""
    # Crawl URLs
    chunks = crawl(urls, max_depth=max_depth, max_pages=max_pages)
    
    # Create embedding store
    store = EmbeddingStore(index_type=index_type)
    store.add_chunks(chunks)
    
    return store


def create_user_index(
    user_id: str,
    urls: List[str],
    save_path: Optional[str] = None,
    **crawl_kwargs
) -> EmbeddingStore:
    """Create and optionally save a user-specific embedding index."""
    store = process_urls_to_embeddings(urls, user_id=user_id, **crawl_kwargs)
    
    if save_path:
        filename = f"{user_id}_index"
        if not save_path.endswith("/"):
            save_path += "/"
        store.save_index(f"{save_path}{filename}")
    
    return store


def load_user_index(user_id: str, load_path: str) -> EmbeddingStore:
    """Load a user-specific embedding index."""
    store = EmbeddingStore()
    filename = f"{user_id}_index"
    if not load_path.endswith("/"):
        load_path += "/"
    store.load_index(f"{load_path}{filename}")
    return store


# Testing functions
def test_embedding_store():
    """Test the embedding store with sample data."""
    # Sample chunks
    test_chunks = [
        {
            "text": "Jellyfish are marine animals with umbrella-shaped bells and trailing tentacles.",
            "metadata": {"url": "https://example.com/jellyfish", "title": "Jellyfish Facts"}
        },
        {
            "text": "Dogs are domesticated mammals that are popular pets worldwide.",
            "metadata": {"url": "https://example.com/dogs", "title": "Dog Information"}
        },
        {
            "text": "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
            "metadata": {"url": "https://example.com/ml", "title": "Machine Learning Guide"}
        }
    ]
    
    # Create store and add chunks
    store = EmbeddingStore()
    store.add_chunks(test_chunks)
    
    # Test search
    results = store.search("sea creatures with tentacles", k=2)
    
    print("Test Results:")
    print(f"Total chunks: {store.get_stats()['total_chunks']}")
    print(f"Search results for 'sea creatures with tentacles':")
    for i, (metadata, score) in enumerate(results):
        print(f"  {i+1}. {metadata['title']} (score: {score:.3f})")
    
    return store


if __name__ == "__main__":
    # Run test
    test_embedding_store()
