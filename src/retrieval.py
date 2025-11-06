from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

from .embedding import EmbeddingStore, load_user_index

logger = logging.getLogger(__name__)


class RetrievalSystem:
    """Retrieval system for querying user-specific FAISS indices."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    async def query_user_knowledge(
        self, 
        user_id: str, 
        query: str, 
        k: int = 5,
        min_similarity: float = 0.3
    ) -> List[Dict]:
        """
        Query user's knowledge base for relevant chunks.
        
        Args:
            user_id: User's unique identifier
            query: Search query
            k: Number of results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of relevant chunks with metadata and similarity scores
        """
        try:
            # Load user's FAISS index
            index_path = os.path.join(self.data_dir, f"{user_id}_index")
            if not os.path.exists(f"{index_path}.faiss"):
                logger.warning(f"No knowledge base found for user {user_id}")
                return []
            
            store = load_user_index(user_id, self.data_dir)
            
            # Search for similar chunks
            results = store.search(query, k=k)
            
            # Filter by similarity threshold
            filtered_results = [
                (metadata, score) for metadata, score in results 
                if score >= min_similarity
            ]
            
            # Format results
            formatted_results = []
            for metadata, score in filtered_results:
                result = {
                    "text": metadata.get("text", ""),
                    "source_url": metadata.get("url", ""),
                    "title": metadata.get("title", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "similarity_score": score,
                    "user_id": user_id
                }
                formatted_results.append(result)
            
            logger.info(f"Retrieved {len(formatted_results)} results for user {user_id}")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Failed to query knowledge base for user {user_id}: {e}")
            return []
    
    async def get_user_knowledge_stats(self, user_id: str) -> Dict:
        """Get statistics about user's knowledge base."""
        try:
            index_path = os.path.join(self.data_dir, f"{user_id}_index")
            if not os.path.exists(f"{index_path}.faiss"):
                return {
                    "total_chunks": 0,
                    "has_knowledge_base": False,
                    "index_size_mb": 0
                }
            
            store = load_user_index(user_id, self.data_dir)
            stats = store.get_stats()
            
            # Calculate file size
            faiss_size = os.path.getsize(f"{index_path}.faiss") / (1024 * 1024)  # MB
            
            return {
                "total_chunks": stats["total_chunks"],
                "has_knowledge_base": True,
                "index_size_mb": round(faiss_size, 2),
                "dimension": stats["dimension"],
                "index_type": stats["index_type"]
            }
            
        except Exception as e:
            logger.error(f"Failed to get knowledge stats for user {user_id}: {e}")
            return {
                "total_chunks": 0,
                "has_knowledge_base": False,
                "index_size_mb": 0
            }
    
    async def search_with_filters(
        self,
        user_id: str,
        query: str,
        source_urls: Optional[List[str]] = None,
        k: int = 5,
        min_similarity: float = 0.3
    ) -> List[Dict]:
        """
        Search with additional filters (e.g., specific source URLs).
        
        Args:
            user_id: User's unique identifier
            query: Search query
            source_urls: Optional list of source URLs to filter by
            k: Number of results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of filtered results
        """
        # Get all results first
        results = await self.query_user_knowledge(user_id, query, k=k*2, min_similarity=min_similarity)
        
        # Apply source URL filter if specified
        if source_urls:
            filtered_results = [
                result for result in results 
                if result["source_url"] in source_urls
            ]
        else:
            filtered_results = results
        
        # Return top k results
        return filtered_results[:k]
    
    async def get_similar_chunks(
        self,
        user_id: str,
        reference_text: str,
        k: int = 5,
        min_similarity: float = 0.3
    ) -> List[Dict]:
        """
        Find chunks similar to a reference text.
        
        Args:
            user_id: User's unique identifier
            reference_text: Text to find similar chunks for
            k: Number of results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of similar chunks
        """
        return await self.query_user_knowledge(
            user_id, reference_text, k=k, min_similarity=min_similarity
        )


# Global retrieval system instance
_retrieval_system: Optional[RetrievalSystem] = None


async def get_retrieval_system() -> RetrievalSystem:
    """Get or create the global retrieval system instance."""
    global _retrieval_system
    
    if _retrieval_system is None:
        _retrieval_system = RetrievalSystem()
    
    return _retrieval_system


# Integration functions for FastAPI
async def search_user_knowledge(
    user_id: str, 
    query: str, 
    k: int = 5,
    min_similarity: float = 0.3
) -> List[Dict]:
    """Search user's knowledge base."""
    retrieval = await get_retrieval_system()
    return await retrieval.query_user_knowledge(user_id, query, k, min_similarity)


async def get_knowledge_stats(user_id: str) -> Dict:
    """Get user's knowledge base statistics."""
    retrieval = await get_retrieval_system()
    return await retrieval.get_user_knowledge_stats(user_id)


# Example usage and testing
async def test_retrieval_system():
    """Test the retrieval system."""
    try:
        retrieval = RetrievalSystem()
        
        # Test with a dummy user (you'd need to have created an index first)
        test_user_id = "test_user_123"
        
        # Get stats
        stats = await retrieval.get_user_knowledge_stats(test_user_id)
        print(f"Knowledge stats: {stats}")
        
        # Test search (will return empty if no index exists)
        results = await retrieval.query_user_knowledge(
            test_user_id, 
            "test query", 
            k=3
        )
        print(f"Search results: {len(results)} found")
        
        print("Retrieval system test completed")
        
    except Exception as e:
        print(f"Retrieval test failed: {e}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_retrieval_system())
