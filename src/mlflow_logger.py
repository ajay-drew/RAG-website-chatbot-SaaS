from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Any
from datetime import datetime

import mlflow
import mlflow.sklearn
import mlflow.pytorch
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


class MLflowLogger:
    """MLflow logging utility for tracking experiments and models."""
    
    def __init__(self, tracking_uri: Optional[str] = None):
        self.tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "mlruns")
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient()
        self.experiment_name = "rag_saas_experiments"
        self._setup_experiment()
    
    def _setup_experiment(self):
        """Set up MLflow experiment."""
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(self.experiment_name)
                logger.info(f"Created experiment: {self.experiment_name}")
            else:
                experiment_id = experiment.experiment_id
                logger.info(f"Using existing experiment: {self.experiment_name}")
            
            self.experiment_id = experiment_id
            
        except Exception as e:
            logger.error(f"Failed to setup experiment: {e}")
            # Fallback to default experiment
            self.experiment_id = "0"
    
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None):
        """Start a new MLflow run."""
        try:
            run = mlflow.start_run(
                experiment_id=self.experiment_id,
                run_name=run_name,
                tags=tags or {}
            )
            logger.info(f"Started MLflow run: {run.info.run_id}")
            return run
            
        except Exception as e:
            logger.error(f"Failed to start run: {e}")
            return None
    
    def end_run(self):
        """End the current MLflow run."""
        try:
            mlflow.end_run()
            logger.info("Ended MLflow run")
        except Exception as e:
            logger.error(f"Failed to end run: {e}")
    
    def log_crawl_metrics(
        self,
        user_id: str,
        urls: List[str],
        chunks_count: int,
        pages_crawled: int,
        crawl_duration: float,
        success_rate: float
    ):
        """Log crawling metrics."""
        try:
            with self.start_run(run_name=f"crawl_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log parameters
                mlflow.log_param("user_id", user_id)
                mlflow.log_param("urls_count", len(urls))
                mlflow.log_param("urls", urls)
                
                # Log metrics
                mlflow.log_metric("chunks_count", chunks_count)
                mlflow.log_metric("pages_crawled", pages_crawled)
                mlflow.log_metric("crawl_duration_seconds", crawl_duration)
                mlflow.log_metric("success_rate", success_rate)
                mlflow.log_metric("chunks_per_page", chunks_count / max(pages_crawled, 1))
                
                # Log tags
                mlflow.set_tag("task_type", "crawling")
                mlflow.set_tag("user_id", user_id)
                
        except Exception as e:
            logger.error(f"Failed to log crawl metrics: {e}")
    
    def log_embedding_metrics(
        self,
        user_id: str,
        chunks_count: int,
        embedding_duration: float,
        model_name: str,
        vector_dimension: int,
        index_size_mb: float
    ):
        """Log embedding metrics."""
        try:
            with self.start_run(run_name=f"embedding_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log parameters
                mlflow.log_param("user_id", user_id)
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("vector_dimension", vector_dimension)
                
                # Log metrics
                mlflow.log_metric("chunks_count", chunks_count)
                mlflow.log_metric("embedding_duration_seconds", embedding_duration)
                mlflow.log_metric("index_size_mb", index_size_mb)
                mlflow.log_metric("vectors_per_second", chunks_count / max(embedding_duration, 0.001))
                
                # Log tags
                mlflow.set_tag("task_type", "embedding")
                mlflow.set_tag("user_id", user_id)
                mlflow.set_tag("model", model_name)
                
        except Exception as e:
            logger.error(f"Failed to log embedding metrics: {e}")
    
    def log_query_metrics(
        self,
        user_id: str,
        query: str,
        results_count: int,
        query_duration: float,
        avg_similarity: float,
        min_similarity: float
    ):
        """Log query metrics."""
        try:
            with self.start_run(run_name=f"query_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log parameters
                mlflow.log_param("user_id", user_id)
                mlflow.log_param("query_length", len(query))
                mlflow.log_param("min_similarity", min_similarity)
                
                # Log metrics
                mlflow.log_metric("results_count", results_count)
                mlflow.log_metric("query_duration_seconds", query_duration)
                mlflow.log_metric("avg_similarity", avg_similarity)
                mlflow.log_metric("queries_per_second", 1 / max(query_duration, 0.001))
                
                # Log tags
                mlflow.set_tag("task_type", "query")
                mlflow.set_tag("user_id", user_id)
                
        except Exception as e:
            logger.error(f"Failed to log query metrics: {e}")
    
    def log_model(
        self,
        model,
        model_name: str,
        model_type: str = "embedding",
        user_id: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None
    ):
        """Log a model to MLflow."""
        try:
            with self.start_run(run_name=f"model_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log model based on type
                if model_type == "embedding":
                    # For sentence transformers, we'll log as a generic model
                    mlflow.sklearn.log_model(
                        model,
                        "model",
                        registered_model_name=f"{model_name}_{user_id}" if user_id else model_name
                    )
                elif model_type == "faiss":
                    # FAISS models are logged as artifacts
                    mlflow.log_artifact(f"data/{user_id}_index.faiss" if user_id else "model.faiss")
                
                # Log parameters
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("model_type", model_type)
                if user_id:
                    mlflow.log_param("user_id", user_id)
                
                # Log metrics
                if metrics:
                    for key, value in metrics.items():
                        mlflow.log_metric(key, value)
                
                # Log tags
                mlflow.set_tag("model_type", model_type)
                if user_id:
                    mlflow.set_tag("user_id", user_id)
                
        except Exception as e:
            logger.error(f"Failed to log model: {e}")
    
    def log_artifacts(self, artifacts_dir: str, artifact_path: str = "artifacts"):
        """Log artifacts to MLflow."""
        try:
            mlflow.log_artifacts(artifacts_dir, artifact_path)
            logger.info(f"Logged artifacts from {artifacts_dir}")
        except Exception as e:
            logger.error(f"Failed to log artifacts: {e}")
    
    def get_experiment_runs(self, user_id: Optional[str] = None) -> List[Dict]:
        """Get experiment runs, optionally filtered by user_id."""
        try:
            runs = self.client.search_runs(
                experiment_ids=[self.experiment_id],
                filter_string=f"tags.user_id = '{user_id}'" if user_id else None
            )
            
            run_data = []
            for run in runs:
                run_data.append({
                    "run_id": run.info.run_id,
                    "run_name": run.data.tags.get("mlflow.runName", ""),
                    "start_time": run.info.start_time,
                    "end_time": run.info.end_time,
                    "status": run.info.status,
                    "user_id": run.data.tags.get("user_id", ""),
                    "task_type": run.data.tags.get("task_type", ""),
                    "metrics": run.data.metrics,
                    "params": run.data.params
                })
            
            return run_data
            
        except Exception as e:
            logger.error(f"Failed to get experiment runs: {e}")
            return []
    
    def get_user_metrics(self, user_id: str) -> Dict[str, Any]:
        """Get aggregated metrics for a user."""
        try:
            runs = self.get_experiment_runs(user_id)
            
            if not runs:
                return {"error": "No runs found for user"}
            
            # Aggregate metrics
            total_chunks = sum(run["metrics"].get("chunks_count", 0) for run in runs)
            total_queries = len([run for run in runs if run["task_type"] == "query"])
            avg_similarity = sum(run["metrics"].get("avg_similarity", 0) for run in runs if run["task_type"] == "query") / max(total_queries, 1)
            
            return {
                "user_id": user_id,
                "total_runs": len(runs),
                "total_chunks": total_chunks,
                "total_queries": total_queries,
                "avg_similarity": avg_similarity,
                "runs_by_type": {
                    "crawling": len([run for run in runs if run["task_type"] == "crawling"]),
                    "embedding": len([run for run in runs if run["task_type"] == "embedding"]),
                    "query": len([run for run in runs if run["task_type"] == "query"])
                }
            }
            
        except Exception as e:
            logger.error(f"Failed to get user metrics: {e}")
            return {"error": str(e)}


# Global MLflow logger instance
_mlflow_logger: Optional[MLflowLogger] = None


def get_mlflow_logger() -> MLflowLogger:
    """Get or create the global MLflow logger instance."""
    global _mlflow_logger
    
    if _mlflow_logger is None:
        _mlflow_logger = MLflowLogger()
    
    return _mlflow_logger


# Integration functions
def log_crawl_experiment(
    user_id: str,
    urls: List[str],
    chunks_count: int,
    pages_crawled: int,
    crawl_duration: float,
    success_rate: float
):
    """Log crawling experiment."""
    logger = get_mlflow_logger()
    logger.log_crawl_metrics(
        user_id, urls, chunks_count, pages_crawled, crawl_duration, success_rate
    )


def log_embedding_experiment(
    user_id: str,
    chunks_count: int,
    embedding_duration: float,
    model_name: str = "all-MiniLM-L6-v2",
    vector_dimension: int = 384,
    index_size_mb: float = 0.0
):
    """Log embedding experiment."""
    logger = get_mlflow_logger()
    logger.log_embedding_metrics(
        user_id, chunks_count, embedding_duration, model_name, vector_dimension, index_size_mb
    )


def log_query_experiment(
    user_id: str,
    query: str,
    results_count: int,
    query_duration: float,
    avg_similarity: float,
    min_similarity: float = 0.3
):
    """Log query experiment."""
    logger = get_mlflow_logger()
    logger.log_query_metrics(
        user_id, query, results_count, query_duration, avg_similarity, min_similarity
    )


# Example usage and testing
def test_mlflow_logger():
    """Test the MLflow logger functionality."""
    try:
        logger = MLflowLogger()
        
        # Test logging crawl metrics
        logger.log_crawl_metrics(
            user_id="test_user",
            urls=["https://example.com"],
            chunks_count=10,
            pages_crawled=1,
            crawl_duration=5.2,
            success_rate=1.0
        )
        
        # Test logging embedding metrics
        logger.log_embedding_metrics(
            user_id="test_user",
            chunks_count=10,
            embedding_duration=2.1,
            model_name="all-MiniLM-L6-v2",
            vector_dimension=384,
            index_size_mb=0.5
        )
        
        # Test getting user metrics
        metrics = logger.get_user_metrics("test_user")
        print(f"User metrics: {metrics}")
        
        print("MLflow logger test completed successfully")
        
    except Exception as e:
        print(f"MLflow logger test failed: {e}")


if __name__ == "__main__":
    test_mlflow_logger()
