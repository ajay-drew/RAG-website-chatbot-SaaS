"""
Synchronous ingestion functions to replace Celery tasks.
"""

from __future__ import annotations

import logging
import os
from typing import List, Dict, Any

from .crawler import crawl
from .embedding import process_urls_to_embeddings

logger = logging.getLogger(__name__)


def ingest_urls_sync(user_id: str, urls: List[str]) -> Dict[str, Any]:
    """
    Synchronous ingestion: crawl URLs and create embeddings.
    
    Args:
        user_id: User's unique identifier
        urls: List of URLs to crawl (1-5 max)
        
    Returns:
        Dictionary with status, message, and metadata
    """
    try:
        # Validate inputs
        if not user_id or not urls:
            raise ValueError("user_id and urls are required")
        
        if len(urls) > 5:
            raise ValueError("Maximum 5 URLs allowed per request")
        
        if len(urls) == 0:
            raise ValueError("At least one URL is required")
        
        # Usage limit is validated at the API layer; no async calls here
        
        logger.info(f"Starting crawl for user {user_id}: {urls}")
        
        # Crawl URLs
        chunks = crawl(urls, max_depth=3, max_pages=50, timeout=15)
        
        if not chunks:
            raise ValueError("No content extracted from URLs")
        
        logger.info(f"Creating embeddings for {len(chunks)} chunks")
        
        # Create embeddings and store in FAISS
        store = process_urls_to_embeddings(
            urls=urls,
            user_id=user_id,
            max_depth=3,
            max_pages=50,
            index_type="flat_l2"
        )
        
        # Persist user index to disk for retrieval
        try:
            os.makedirs("data", exist_ok=True)
            store.save_index(f"data/{user_id}_index")
        except Exception as save_exc:
            logger.error(f"Failed to save FAISS index for user {user_id}: {save_exc}")
        
        # Save metadata to Supabase and track usage in Redis (fire-and-forget)
        try:
            import asyncio
            from .supabase_client import store_crawl_results
            from .redis_client import track_crawl_usage

            def _schedule(coro):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(coro)
                except RuntimeError:
                    asyncio.run(coro)

            _schedule(store_crawl_results(user_id, urls, chunks, sites_used=len(urls)))
            _schedule(track_crawl_usage(user_id, urls))
        except ImportError as e:
            logger.warning(f"Optional clients not available: {e}")
        
        result_message = f"Ingested {len(chunks)} chunks from {len(urls)} URLs for user {user_id}"
        logger.info(result_message)
        
        return {
            "status": "success",
            "message": result_message,
            "chunks_count": len(chunks),
            "urls_count": len(urls),
            "user_id": user_id
        }
        
    except Exception as exc:
        logger.error(f"Ingestion failed for user {user_id}: {exc}")
        return {
            "status": "error",
            "message": f"Ingestion failed: {str(exc)}",
            "error": str(exc),
            "user_id": user_id
        }


async def ingest_urls_async(user_id: str, urls: List[str]) -> Dict[str, Any]:
    """
    Async ingestion for use inside FastAPI event loop.
    Crawls URLs (async), embeds, saves FAISS, and schedules metadata/usage updates.
    """
    try:
        # Validate inputs
        if not user_id or not urls:
            raise ValueError("user_id and urls are required")
        if len(urls) > 5:
            raise ValueError("Maximum 5 URLs allowed per request")
        if len(urls) == 0:
            raise ValueError("At least one URL is required")

        logger.info(f"Starting crawl for user {user_id}: {urls}")

        # Crawl URLs (async)
        chunks = await crawl(urls, max_depth=3, max_pages=50, timeout=15)
        if not chunks:
            raise ValueError("No content extracted from URLs")

        logger.info(f"Creating embeddings for {len(chunks)} chunks")

        # Create embeddings and store in FAISS
        store = process_urls_to_embeddings(
            urls=urls,
            user_id=user_id,
            max_depth=3,
            max_pages=50,
            index_type="flat_l2"
        )

        # Persist user index to disk
        try:
            os.makedirs("data", exist_ok=True)
            store.save_index(f"data/{user_id}_index")
        except Exception as save_exc:
            logger.error(f"Failed to save FAISS index for user {user_id}: {save_exc}")

        # Fire-and-forget metadata/usage updates
        try:
            import asyncio
            from .supabase_client import store_crawl_results
            from .redis_client import track_crawl_usage
            asyncio.create_task(store_crawl_results(user_id, urls, chunks, sites_used=len(urls)))
            asyncio.create_task(track_crawl_usage(user_id, urls))
        except Exception as e:
            logger.warning(f"Optional async updates failed to schedule: {e}")

        result_message = f"Ingested {len(chunks)} chunks from {len(urls)} URLs for user {user_id}"
        logger.info(result_message)

        return {
            "status": "success",
            "message": result_message,
            "chunks_count": len(chunks),
            "urls_count": len(urls),
            "user_id": user_id
        }
    except Exception as exc:
        logger.error(f"Ingestion failed for user {user_id}: {exc}")
        return {
            "status": "error",
            "message": f"Ingestion failed: {str(exc)}",
            "error": str(exc),
            "user_id": user_id
        }


def embed_chunks_sync(user_id: str, chunks: List[dict]) -> Dict[str, Any]:
    """
    Synchronous embedding for existing chunks.
    
    Args:
        user_id: User's unique identifier
        chunks: List of text chunks to embed
        
    Returns:
        Dictionary with status, message, and metadata
    """
    try:
        # Validate inputs
        if not user_id or not chunks:
            raise ValueError("user_id and chunks are required")
        
        logger.info(f"Creating embeddings for {len(chunks)} chunks for user {user_id}")
        
        # Create embedding store
        from .embedding import EmbeddingStore
        store = EmbeddingStore(index_type="flat_l2")
        store.add_chunks(chunks)
        
        # Save to user-specific file
        os.makedirs("data", exist_ok=True)
        store.save_index(f"data/{user_id}_index")
        
        result_message = f"Embedded {len(chunks)} chunks for user {user_id}"
        logger.info(result_message)
        
        return {
            "status": "success",
            "message": result_message,
            "chunks_count": len(chunks),
            "user_id": user_id
        }
        
    except Exception as exc:
        logger.error(f"Embedding failed for user {user_id}: {exc}")
        return {
            "status": "error",
            "message": f"Embedding failed: {str(exc)}",
            "error": str(exc),
            "user_id": user_id
        }


def cleanup_user_data_sync(user_id: str) -> Dict[str, Any]:
    """
    Synchronous cleanup for user data.
    
    Args:
        user_id: User's unique identifier
        
    Returns:
        Dictionary with status, message, and metadata
    """
    try:
        logger.info(f"Cleaning up data for user {user_id}")
        
        # Remove FAISS index files
        index_files = [
            f"data/{user_id}_index.faiss",
            f"data/{user_id}_index.metadata",
            f"data/{user_id}_index.config"
        ]
        
        removed_files = []
        for file_path in index_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                removed_files.append(file_path)
        
        result_message = f"Cleaned up {len(removed_files)} files for user {user_id}"
        logger.info(result_message)
        
        return {
            "status": "success",
            "message": result_message,
            "removed_files": removed_files,
            "user_id": user_id
        }
        
    except Exception as exc:
        logger.error(f"Cleanup failed for user {user_id}: {exc}")
        return {
            "status": "error",
            "message": f"Cleanup failed: {str(exc)}",
            "error": str(exc),
            "user_id": user_id
        }
