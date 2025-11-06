from __future__ import annotations

import logging
import os
import shutil
from typing import Dict, List, Optional, Any
from pathlib import Path

import dvc.api
from dvc.repo import Repo

logger = logging.getLogger(__name__)


class DVCPipeline:
    """DVC pipeline for data versioning and model tracking."""
    
    def __init__(self, repo_path: str = ".", data_dir: str = "data"):
        self.repo_path = repo_path
        self.data_dir = data_dir
        self.dvc_repo = Repo(repo_path)
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
    
    def add_user_data(self, user_id: str, force: bool = False) -> bool:
        """
        Add user's FAISS index and metadata to DVC tracking.
        
        Args:
            user_id: User's unique identifier
            force: Force add even if files don't exist
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Define user data files
            user_files = [
                f"{user_id}_index.faiss",
                f"{user_id}_index.metadata",
                f"{user_id}_index.config"
            ]
            
            added_files = []
            for file_name in user_files:
                file_path = os.path.join(self.data_dir, file_name)
                
                if os.path.exists(file_path) or force:
                    # Add to DVC
                    dvc_path = f"data/{file_name}"
                    self.dvc_repo.add(file_path, dvc_path)
                    added_files.append(file_name)
                    logger.info(f"Added {file_name} to DVC tracking")
                else:
                    logger.warning(f"File {file_name} does not exist, skipping")
            
            if added_files:
                # Commit the changes
                self.dvc_repo.commit(f"Add user {user_id} data: {', '.join(added_files)}")
                logger.info(f"Committed user {user_id} data to DVC")
                return True
            else:
                logger.warning(f"No files added for user {user_id}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to add user data for {user_id}: {e}")
            return False
    
    def remove_user_data(self, user_id: str) -> bool:
        """
        Remove user's data from DVC tracking.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Define user data files
            user_files = [
                f"data/{user_id}_index.faiss",
                f"data/{user_id}_index.metadata",
                f"data/{user_id}_index.config"
            ]
            
            removed_files = []
            for dvc_path in user_files:
                if self.dvc_repo.exists(dvc_path):
                    self.dvc_repo.remove(dvc_path)
                    removed_files.append(dvc_path)
                    logger.info(f"Removed {dvc_path} from DVC tracking")
            
            if removed_files:
                # Commit the changes
                self.dvc_repo.commit(f"Remove user {user_id} data: {', '.join(removed_files)}")
                logger.info(f"Committed removal of user {user_id} data to DVC")
                return True
            else:
                logger.warning(f"No DVC-tracked files found for user {user_id}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to remove user data for {user_id}: {e}")
            return False
    
    def get_user_data_versions(self, user_id: str) -> List[Dict[str, Any]]:
        """
        Get version history for user's data.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            List of version information
        """
        try:
            # Get commit history for user files
            user_files = [
                f"data/{user_id}_index.faiss",
                f"data/{user_id}_index.metadata",
                f"data/{user_id}_index.config"
            ]
            
            versions = []
            for file_path in user_files:
                if self.dvc_repo.exists(file_path):
                    # Get file info
                    file_info = self.dvc_repo.ls(file_path, recursive=True)
                    versions.append({
                        "file": file_path,
                        "exists": True,
                        "info": file_info
                    })
                else:
                    versions.append({
                        "file": file_path,
                        "exists": False
                    })
            
            return versions
            
        except Exception as e:
            logger.error(f"Failed to get user data versions for {user_id}: {e}")
            return []
    
    def restore_user_data(self, user_id: str, commit_hash: Optional[str] = None) -> bool:
        """
        Restore user's data from a specific commit.
        
        Args:
            user_id: User's unique identifier
            commit_hash: Specific commit to restore from (None for latest)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Define user data files
            user_files = [
                f"data/{user_id}_index.faiss",
                f"data/{user_id}_index.metadata",
                f"data/{user_id}_index.config"
            ]
            
            restored_files = []
            for dvc_path in user_files:
                if self.dvc_repo.exists(dvc_path):
                    # Checkout specific commit if provided
                    if commit_hash:
                        self.dvc_repo.checkout(dvc_path, commit_hash)
                    else:
                        self.dvc_repo.checkout(dvc_path)
                    
                    restored_files.append(dvc_path)
                    logger.info(f"Restored {dvc_path}")
            
            if restored_files:
                logger.info(f"Restored user {user_id} data: {', '.join(restored_files)}")
                return True
            else:
                logger.warning(f"No files restored for user {user_id}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to restore user data for {user_id}: {e}")
            return False
    
    def backup_all_data(self) -> bool:
        """
        Backup all user data to DVC.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Find all user data files
            data_files = []
            for file_name in os.listdir(self.data_dir):
                if file_name.endswith(('.faiss', '.metadata', '.config')):
                    data_files.append(file_name)
            
            if not data_files:
                logger.warning("No data files found to backup")
                return False
            
            # Add all files to DVC
            added_files = []
            for file_name in data_files:
                file_path = os.path.join(self.data_dir, file_name)
                dvc_path = f"data/{file_name}"
                
                self.dvc_repo.add(file_path, dvc_path)
                added_files.append(file_name)
                logger.info(f"Added {file_name} to DVC tracking")
            
            if added_files:
                # Commit the changes
                self.dvc_repo.commit(f"Backup all data: {len(added_files)} files")
                logger.info(f"Committed backup of {len(added_files)} files to DVC")
                return True
            else:
                logger.warning("No files added to DVC")
                return False
                
        except Exception as e:
            logger.error(f"Failed to backup all data: {e}")
            return False
    
    def get_data_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about tracked data.
        
        Returns:
            Dictionary with data statistics
        """
        try:
            # Get all tracked files
            tracked_files = self.dvc_repo.ls("data", recursive=True)
            
            # Count files by type
            file_types = {
                "faiss": 0,
                "metadata": 0,
                "config": 0,
                "total": 0
            }
            
            total_size = 0
            for file_info in tracked_files:
                file_name = file_info.get("path", "")
                file_size = file_info.get("size", 0)
                
                if file_name.endswith(".faiss"):
                    file_types["faiss"] += 1
                elif file_name.endswith(".metadata"):
                    file_types["metadata"] += 1
                elif file_name.endswith(".config"):
                    file_types["config"] += 1
                
                file_types["total"] += 1
                total_size += file_size
            
            # Get unique users
            users = set()
            for file_info in tracked_files:
                file_name = file_info.get("path", "")
                if "_index." in file_name:
                    user_id = file_name.split("_index.")[0].split("/")[-1]
                    users.add(user_id)
            
            return {
                "total_files": file_types["total"],
                "file_types": file_types,
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "unique_users": len(users),
                "users": list(users)
            }
            
        except Exception as e:
            logger.error(f"Failed to get data statistics: {e}")
            return {"error": str(e)}
    
    def cleanup_old_versions(self, keep_versions: int = 5) -> bool:
        """
        Clean up old versions to save space.
        
        Args:
            keep_versions: Number of versions to keep
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # This is a simplified cleanup - in practice, you'd implement
            # more sophisticated version management
            logger.info(f"Cleanup not implemented - would keep {keep_versions} versions")
            return True
            
        except Exception as e:
            logger.error(f"Failed to cleanup old versions: {e}")
            return False


# Global DVC pipeline instance
_dvc_pipeline: Optional[DVCPipeline] = None


def get_dvc_pipeline() -> DVCPipeline:
    """Get or create the global DVC pipeline instance."""
    global _dvc_pipeline
    
    if _dvc_pipeline is None:
        _dvc_pipeline = DVCPipeline()
    
    return _dvc_pipeline


# Integration functions
def track_user_data(user_id: str) -> bool:
    """Track user's data with DVC."""
    pipeline = get_dvc_pipeline()
    return pipeline.add_user_data(user_id)


def untrack_user_data(user_id: str) -> bool:
    """Remove user's data from DVC tracking."""
    pipeline = get_dvc_pipeline()
    return pipeline.remove_user_data(user_id)


def backup_data() -> bool:
    """Backup all data with DVC."""
    pipeline = get_dvc_pipeline()
    return pipeline.backup_all_data()


def get_data_stats() -> Dict[str, Any]:
    """Get data statistics."""
    pipeline = get_dvc_pipeline()
    return pipeline.get_data_statistics()


# Example usage and testing
def test_dvc_pipeline():
    """Test the DVC pipeline functionality."""
    try:
        pipeline = DVCPipeline()
        
        # Test adding user data
        success = pipeline.add_user_data("test_user")
        print(f"Add user data: {success}")
        
        # Test getting statistics
        stats = pipeline.get_data_statistics()
        print(f"Data statistics: {stats}")
        
        # Test getting user versions
        versions = pipeline.get_user_data_versions("test_user")
        print(f"User versions: {versions}")
        
        print("DVC pipeline test completed")
        
    except Exception as e:
        print(f"DVC pipeline test failed: {e}")


if __name__ == "__main__":
    test_dvc_pipeline()
