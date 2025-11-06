import pytest
import asyncio
import os
import tempfile
from unittest.mock import Mock, patch

# Add project root to path
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.supabase_client import SupabaseClient
from src.redis_client import RedisClient
from src.crawler import crawl
from src.embedding import EmbeddingStore
from src.retrieval import RetrievalSystem
from src.ingestion import ingest_urls_sync
from src.mlflow_logger import MLflowLogger
from src.dvc_pipeline import DVCPipeline


class TestSupabaseClient:
    """Test Supabase client functionality."""
    
    @pytest.fixture
    def supabase_client(self):
        """Create a test Supabase client."""
        return SupabaseClient()
    
    @pytest.mark.asyncio
    async def test_initialize(self, supabase_client):
        """Test client initialization."""
        # Mock the initialization to avoid actual Supabase calls
        with patch.object(supabase_client, '_create_tables') as mock_create_tables:
            await supabase_client.initialize()
            assert supabase_client._initialized == True
            mock_create_tables.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_authenticate_user(self, supabase_client):
        """Test user authentication."""
        # Mock the authentication
        with patch.object(supabase_client, 'async_client') as mock_client:
            mock_client.auth.sign_in_with_password.return_value = Mock(
                user=Mock(id="test_user_id"),
                session=Mock(access_token="test_token")
            )
            
            with patch.object(supabase_client, '_ensure_user_exists'):
                token, user_id = await supabase_client.authenticate_user("test@example.com", "password")
                assert token == "test_token"
                assert user_id == "test_user_id"
    
    @pytest.mark.asyncio
    async def test_update_user_metadata(self, supabase_client):
        """Test metadata update."""
        with patch.object(supabase_client, 'async_client') as mock_client:
            mock_client.table.return_value.select.return_value.eq.return_value.execute.return_value.data = []
            mock_client.table.return_value.insert.return_value.execute.return_value.data = [{"user_id": "test", "urls_json": "[]"}]
            
            metadata = await supabase_client.update_user_metadata("test_user", ["https://example.com"])
            assert metadata["user_id"] == "test"


class TestRedisClient:
    """Test Redis client functionality."""
    
    @pytest.fixture
    def redis_client(self):
        """Create a test Redis client."""
        return RedisClient("redis://localhost:6379")
    
    @pytest.mark.asyncio
    async def test_initialize(self, redis_client):
        """Test Redis client initialization."""
        with patch.object(redis_client, '_test_connection'):
            await redis_client.initialize()
            assert redis_client._initialized == True
    
    @pytest.mark.asyncio
    async def test_get_sites_used(self, redis_client):
        """Test getting sites used count."""
        with patch.object(redis_client, 'redis') as mock_redis:
            mock_redis.get.return_value = "3"
            
            sites_used = await redis_client.get_sites_used("test_user")
            assert sites_used == 3
    
    @pytest.mark.asyncio
    async def test_increment_sites_used(self, redis_client):
        """Test incrementing sites used."""
        with patch.object(redis_client, 'redis') as mock_redis:
            mock_redis.get.return_value = "2"  # Current count
            mock_redis.incr.return_value = 3   # After increment
            mock_redis.expire.return_value = True
            
            with patch.object(redis_client, '_check_monthly_reset'):
                success = await redis_client.increment_sites_used("test_user")
                assert success == True


class TestCrawler:
    """Test crawler functionality."""
    
    def test_crawl_with_valid_urls(self):
        """Test crawling with valid URLs."""
        # Mock the crawler dependencies
        with patch('src.crawler.can_crawl', return_value=True):
            with patch('src.crawler._setup_driver') as mock_driver:
                with patch('src.crawler._fetch_html', return_value="<html><body>Test content</body></html>"):
                    with patch('src.crawler._extract_text_links_metadata', return_value=("Test text", set(), {"url": "https://example.com"})):
                        with patch('src.crawler._chunk_text', return_value=[{"text": "Test chunk", "metadata": {"url": "https://example.com"}}]):
                            mock_driver.return_value.quit.return_value = None
                            
                            chunks = crawl(["https://example.com"], max_depth=1, max_pages=1)
                            assert len(chunks) > 0
                            assert chunks[0]["text"] == "Test chunk"
    
    def test_crawl_with_invalid_urls(self):
        """Test crawling with invalid URLs."""
        with pytest.raises(ValueError):
            crawl([])  # Empty URLs
    
    def test_crawl_with_too_many_urls(self):
        """Test crawling with too many URLs."""
        with pytest.raises(ValueError):
            crawl(["https://example.com"] * 6)  # More than 5 URLs


class TestEmbeddingStore:
    """Test embedding store functionality."""
    
    def test_embedding_store_creation(self):
        """Test creating embedding store."""
        store = EmbeddingStore()
        assert store.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert store.dimension == 384
    
    def test_add_chunks(self):
        """Test adding chunks to store."""
        store = EmbeddingStore()
        
        # Mock the model
        with patch.object(store, 'model') as mock_model:
            mock_model.encode.return_value = [[0.1] * 384]  # Mock embedding
            
            chunks = [{"text": "Test chunk", "metadata": {"url": "https://example.com"}}]
            store.add_chunks(chunks)
            
            assert store.index is not None
            assert len(store.metadata_store) == 1
    
    def test_search(self):
        """Test searching in store."""
        store = EmbeddingStore()
        
        # Mock the model and index
        with patch.object(store, 'model') as mock_model:
            with patch.object(store, 'index') as mock_index:
                mock_model.encode.return_value = [[0.1] * 384]
                mock_index.search.return_value = ([[0.5]], [[0]])
                
                store.metadata_store = [{"text": "Test chunk", "url": "https://example.com"}]
                
                results = store.search("test query", k=1)
                assert len(results) == 1
                assert results[0][0]["text"] == "Test chunk"


class TestRetrievalSystem:
    """Test retrieval system functionality."""
    
    @pytest.fixture
    def retrieval_system(self):
        """Create a test retrieval system."""
        return RetrievalSystem()
    
    @pytest.mark.asyncio
    async def test_query_user_knowledge(self, retrieval_system):
        """Test querying user knowledge."""
        with patch.object(retrieval_system, 'get_user_knowledge_stats', return_value={"total_chunks": 0}):
            results = await retrieval_system.query_user_knowledge("test_user", "test query")
            assert results == []  # No knowledge base exists
    
    @pytest.mark.asyncio
    async def test_get_user_knowledge_stats(self, retrieval_system):
        """Test getting user knowledge stats."""
        with patch('os.path.exists', return_value=False):
            stats = await retrieval_system.get_user_knowledge_stats("test_user")
            assert stats["total_chunks"] == 0
            assert stats["has_knowledge_base"] == False


class TestIngestionSync:
    """Test synchronous ingestion helper."""
    
    def test_ingest_success(self):
        """Test successful synchronous ingestion."""
        with patch('src.ingestion.crawl', return_value=[{"text": "Test chunk", "metadata": {"url": "https://example.com"}}]):
            with patch('src.ingestion.process_urls_to_embeddings') as mock_embed:
                with patch('src.ingestion.check_user_crawl_limit', return_value=True):
                    mock_store = Mock()
                    mock_store.get_stats.return_value = {"total_chunks": 1}
                    mock_embed.return_value = mock_store
                    
                    result = ingest_urls_sync("test_user", ["https://example.com"]) 
                    assert result["status"] in ("success", "ok")
                    assert result["urls_count"] == 1
    
    def test_ingest_validation(self):
        """Test input validation for synchronous ingestion."""
        with pytest.raises(ValueError):
            ingest_urls_sync("", ["https://example.com"])  # Empty user_id
        
        with pytest.raises(ValueError):
            ingest_urls_sync("test_user", [])  # Empty URLs
        
        with pytest.raises(ValueError):
            ingest_urls_sync("test_user", ["https://example.com"] * 6)  # Too many URLs


class TestMLflowLogger:
    """Test MLflow logger functionality."""
    
    def test_mlflow_logger_creation(self):
        """Test creating MLflow logger."""
        with patch('mlflow.set_tracking_uri'):
            with patch('mlflow.get_experiment_by_name', return_value=None):
                with patch('mlflow.create_experiment', return_value="test_experiment"):
                    logger = MLflowLogger()
                    assert logger.experiment_name == "rag_saas_experiments"
    
    def test_log_crawl_metrics(self):
        """Test logging crawl metrics."""
        with patch('mlflow.set_tracking_uri'):
            with patch('mlflow.get_experiment_by_name', return_value=None):
                with patch('mlflow.create_experiment', return_value="test_experiment"):
                    with patch('mlflow.start_run'):
                        with patch('mlflow.log_param'):
                            with patch('mlflow.log_metric'):
                                with patch('mlflow.set_tag'):
                                    with patch('mlflow.end_run'):
                                        logger = MLflowLogger()
                                        logger.log_crawl_metrics(
                                            "test_user", ["https://example.com"], 10, 5, 2.5, 1.0
                                        )


class TestDVCPipeline:
    """Test DVC pipeline functionality."""
    
    def test_dvc_pipeline_creation(self):
        """Test creating DVC pipeline."""
        with patch('dvc.repo.Repo'):
            pipeline = DVCPipeline()
            assert pipeline.data_dir == "data"
    
    def test_add_user_data(self):
        """Test adding user data to DVC."""
        with patch('dvc.repo.Repo') as mock_repo:
            with patch('os.path.exists', return_value=True):
                with patch('os.makedirs'):
                    mock_repo.return_value.add.return_value = None
                    mock_repo.return_value.commit.return_value = None
                    
                    pipeline = DVCPipeline()
                    success = pipeline.add_user_data("test_user")
                    assert success == True


class TestIntegrationFlow:
    """Test the complete integration flow."""
    
    @pytest.mark.asyncio
    async def test_complete_flow(self):
        """Test the complete flow from crawl to query."""
        # This is a high-level integration test
        # In practice, you'd mock all the external dependencies
        
        # 1. Mock user authentication
        with patch('src.supabase_client.get_supabase_client') as mock_supabase:
            mock_client = Mock()
            mock_client.authenticate_user.return_value = ("token", "user_id")
            mock_supabase.return_value = mock_client
            
            # 2. Mock crawling
            with patch('src.crawler.crawl', return_value=[{"text": "Test chunk", "metadata": {"url": "https://example.com"}}]):
                # 3. Mock embedding
                with patch('src.embedding.process_urls_to_embeddings') as mock_embed:
                    mock_store = Mock()
                    mock_store.get_stats.return_value = {"total_chunks": 1}
                    mock_embed.return_value = mock_store
                    
                    # 4. Mock retrieval
                    with patch('src.retrieval.get_retrieval_system') as mock_retrieval:
                        mock_retrieval.return_value.query_user_knowledge.return_value = [
                            {"text": "Test chunk", "similarity_score": 0.8}
                        ]
                        
                        # Test the flow
                        from src.retrieval import search_user_knowledge
                        results = await search_user_knowledge("test_user", "test query")
                        assert len(results) == 1
                        assert results[0]["text"] == "Test chunk"


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
