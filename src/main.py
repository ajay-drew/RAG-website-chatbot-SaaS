from __future__ import annotations

import logging
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

from .supabase_client import get_supabase_client, SupabaseClient
from .redis_client import get_redis_client, RedisClient
from .retrieval import get_retrieval_system, RetrievalSystem
from .ingestion import ingest_urls_sync, ingest_urls_async
from .utils import can_crawl
from .generation import generate_answer_with_sources_for_query

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="RAG SaaS API",
    description="DIY Web Crawler RAG SaaS: Crawl websites, query with LLM",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class IngestRequest(BaseModel):
    urls: List[str] = Field(..., min_items=1, max_items=5, description="List of URLs to crawl (1-5 max)")
    
    @validator('urls')
    def validate_urls(cls, v):
        if not v:
            raise ValueError("At least one URL is required")
        if len(v) > 5:
            raise ValueError("Maximum 5 URLs allowed per request")
        return v

class IngestResponse(BaseModel):
    status: str
    message: str
    chunks_count: int = 0
    urls_count: int = 0

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query")
    k: int = Field(5, ge=1, le=20, description="Number of results to return")
    min_similarity: float = Field(0.3, ge=0.0, le=1.0, description="Minimum similarity threshold")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer to the query")
    results: List[Dict] = Field(..., description="Retrieved document chunks")
    total_results: int = Field(..., description="Total number of results found")
    query: str = Field(..., description="Original query")
    sources: List[Dict] = Field(default_factory=list, description="Source information for the answer")

class HealthResponse(BaseModel):
    status: str
    services: Dict

# Dependency to get current user from JWT
async def get_current_user(authorization: Optional[str] = Header(None)) -> str:
    """Extract user_id from JWT token in Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid Authorization header"
        )
    
    token = authorization.split(" ")[1]
    
    try:
        # Verify JWT with Supabase
        supabase = await get_supabase_client()
        
        # For now, we'll use a simple approach
        # In production, you'd verify the JWT properly
        # This is a placeholder - you'd implement proper JWT verification
        user_id = "demo_user"  # Placeholder
        
        return user_id
        
    except Exception as e:
        logger.error(f"JWT verification failed: {e}")
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check Supabase connection
        supabase = await get_supabase_client()
        supabase_status = "healthy"
    except Exception as e:
        supabase_status = f"unhealthy: {str(e)}"
    
    try:
        # Check Redis connection
        redis = await get_redis_client()
        redis_status = "healthy"
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"
    
    return HealthResponse(
        status="healthy" if supabase_status == "healthy" and redis_status == "healthy" else "degraded",
        services={
            "supabase": supabase_status,
            "redis": redis_status
        }
    )

# Ingest endpoint
@app.post("/ingest", response_model=IngestResponse)
async def ingest_urls(
    request: IngestRequest,
    user_id: str = Depends(get_current_user)
):
    """Ingest URLs and create embeddings."""
    try:
        # Validate URLs
        valid_urls = []
        for url in request.urls:
            if can_crawl(url):
                valid_urls.append(url)
            else:
                logger.warning(f"URL blocked by robots.txt: {url}")
        
        if not valid_urls:
            raise HTTPException(
                status_code=400,
                detail="All URLs are blocked by robots.txt"
            )
        
        # Check user's crawl limit
        redis = await get_redis_client()
        can_crawl_check = await redis.get_user_usage_info(user_id)
        if not can_crawl_check["can_crawl"]:
            raise HTTPException(
                status_code=429,
                detail="Monthly crawl limit exceeded"
            )
        
        # Run ingestion asynchronously to support async crawler (Playwright)
        result = await ingest_urls_async(user_id, valid_urls)
        
        logger.info(f"Completed ingestion for user {user_id}: {result['status']}")
        
        return IngestResponse(
            status=result["status"],
            message=result["message"],
            chunks_count=result.get("chunks_count", 0),
            urls_count=result.get("urls_count", 0)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion failed for user {user_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {str(e)}"
        )

# Query endpoint
@app.post("/query", response_model=QueryResponse)
async def query_knowledge(
    request: QueryRequest,
    user_id: str = Depends(get_current_user)
):
    """Query user's knowledge base and generate an answer."""
    try:
        # Get retrieval system
        retrieval = await get_retrieval_system()
        
        # Search knowledge base
        results = await retrieval.query_user_knowledge(
            user_id=user_id,
            query=request.query,
            k=request.k,
            min_similarity=request.min_similarity
        )
        
        # Generate answer using the retrieved documents
        if results:
            try:
                answer_data = generate_answer_with_sources_for_query(
                    question=request.query,
                    documents=results,
                    max_context_length=4000
                )
                answer = answer_data["answer"]
                sources = answer_data["sources"]
            except Exception as e:
                logger.warning(f"Answer generation failed: {e}")
                # Fallback to a simple response if generation fails
                answer = f"I found {len(results)} relevant documents, but couldn't generate a comprehensive answer. Please check the source documents below for more information."
                sources = []
        else:
            answer = "I couldn't find any relevant information in your knowledge base to answer this question. Please try ingesting some content first or adjust your search query."
            sources = []
        
        return QueryResponse(
            answer=answer,
            results=results,
            total_results=len(results),
            query=request.query,
            sources=sources
        )
        
    except Exception as e:
        logger.error(f"Query failed for user {user_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {str(e)}"
        )

# Task endpoints removed - no longer needed without Celery

# User stats endpoint
@app.get("/stats")
async def get_user_stats(user_id: str = Depends(get_current_user)):
    """Get user statistics."""
    try:
        # Get Redis usage stats
        redis = await get_redis_client()
        usage_stats = await redis.get_user_usage_info(user_id)
        
        # Get knowledge base stats
        retrieval = await get_retrieval_system()
        knowledge_stats = await retrieval.get_user_knowledge_stats(user_id)
        
        return {
            "user_id": user_id,
            "usage": usage_stats,
            "knowledge_base": knowledge_stats
        }
        
    except Exception as e:
        logger.error(f"Failed to get user stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get user stats: {str(e)}"
        )

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "RAG SaaS API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=1141)
