from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Union
from uuid import uuid4

from dotenv import load_dotenv
from supabase import Client, create_client
from supabase import create_async_client

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)


class SupabaseClient:
    """Async Supabase client with user authentication and metadata management."""
    
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL")
        self.key = os.getenv("SUPABASE_KEY")
        self.schema = os.getenv("SUPABASE_SCHEMA", "public")
        
        # Defer hard failure; allow app to run without Supabase connectivity
        if not self.url or not self.key:
            logger.warning("Supabase not configured: SUPABASE_URL or SUPABASE_KEY missing")
        
        # Initialize both sync and async clients
        self.sync_client: Optional[Client] = None
        self.async_client: Optional[Client] = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize Supabase clients and create tables if needed."""
        if self._initialized:
            return
        
        try:
            # Create async client (must be awaited to get a real client)
            self.async_client = await create_async_client(self.url, self.key)
            
            # Create sync client for table creation
            self.sync_client = create_client(self.url, self.key)
            
            # Create tables if they don't exist
            await self._create_tables()
            
            self._initialized = True
            logger.info("Supabase client initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Supabase client: {e}")
            raise
    
    async def _create_tables(self) -> None:
        """Create required tables if they don't exist."""
        try:
            # Create users table
            users_sql = """
            CREATE TABLE IF NOT EXISTS users (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                email TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            );
            
            CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
            """
            
            # Create metadata table
            metadata_sql = """
            CREATE TABLE IF NOT EXISTS metadata (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                urls_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                sites_used INTEGER DEFAULT 0,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                UNIQUE(user_id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_metadata_user_id ON metadata(user_id);
            CREATE INDEX IF NOT EXISTS idx_metadata_urls ON metadata USING GIN(urls_json);
            """
            
            # Execute table creation
            await self.async_client.rpc('exec_sql', {'sql': users_sql})
            await self.async_client.rpc('exec_sql', {'sql': metadata_sql})
            
            logger.info("Database tables created/verified successfully")
            
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            # Fallback: try with sync client
            try:
                self.sync_client.postgrest.rpc('exec_sql', {'sql': users_sql})
                self.sync_client.postgrest.rpc('exec_sql', {'sql': metadata_sql})
                logger.info("Tables created using sync client")
            except Exception as sync_e:
                logger.error(f"Failed to create tables with sync client: {sync_e}")
                raise
    
    async def authenticate_user(self, email: str, password: str) -> Tuple[str, str]:
        """
        Authenticate user via email/password and return JWT token and user_id.
        
        Args:
            email: User's email address
            password: User's password
            
        Returns:
            Tuple of (jwt_token, user_id)
            
        Raises:
            ValueError: If authentication fails
        """
        if not self.async_client:
            await self.initialize()
        
        try:
            # Authenticate user
            auth_response = await self.async_client.auth.sign_in_with_password({
                "email": email,
                "password": password
            })
            
            if not auth_response.user:
                raise ValueError("Authentication failed: Invalid credentials")
            
            user_id = auth_response.user.id
            jwt_token = auth_response.session.access_token
            
            # Ensure user exists in our users table
            await self._ensure_user_exists(user_id, email)
            
            logger.info(f"User authenticated successfully: {email}")
            return jwt_token, user_id
            
        except Exception as e:
            logger.error(f"Authentication failed for {email}: {e}")
            raise ValueError(f"Authentication failed: {str(e)}")
    
    async def _ensure_user_exists(self, user_id: str, email: str) -> None:
        """Ensure user exists in users table, create if not."""
        try:
            # Check if user exists
            result = await self.async_client.table("users").select("id").eq("id", user_id).execute()
            
            if not result.data:
                # Create user
                await self.async_client.table("users").insert({
                    "id": user_id,
                    "email": email
                }).execute()
                logger.info(f"Created user record for {email}")
            
        except Exception as e:
            logger.error(f"Failed to ensure user exists: {e}")
            raise
    
    async def get_user_metadata(self, user_id: str) -> Optional[Dict]:
        """
        Get user's metadata including URLs and site usage.
        
        Args:
            user_id: User's UUID
            
        Returns:
            User metadata dict or None if not found
        """
        if not self.async_client:
            await self.initialize()
        
        try:
            result = await self.async_client.table("metadata").select("*").eq("user_id", user_id).execute()
            
            if result.data:
                metadata = result.data[0]
                # Parse JSONB field
                if isinstance(metadata.get("urls_json"), str):
                    metadata["urls_json"] = json.loads(metadata["urls_json"])
                return metadata
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get user metadata for {user_id}: {e}")
            return None
    
    async def update_user_metadata(
        self, 
        user_id: str, 
        urls: List[str], 
        sites_used: Optional[int] = None
    ) -> Dict:
        """
        Update user's metadata atomically.
        
        Args:
            user_id: User's UUID
            urls: List of URLs to store
            sites_used: Number of sites used (optional, will increment if not provided)
            
        Returns:
            Updated metadata dict
        """
        if not self.async_client:
            await self.initialize()
        
        try:
            # Get current metadata
            current_metadata = await self.get_user_metadata(user_id)
            
            if current_metadata:
                # Update existing metadata
                update_data = {
                    "urls_json": json.dumps(urls),
                    "updated_at": datetime.now(timezone.utc).isoformat()
                }
                
                if sites_used is not None:
                    update_data["sites_used"] = sites_used
                else:
                    # Increment sites_used
                    update_data["sites_used"] = current_metadata.get("sites_used", 0) + 1
                
                result = await self.async_client.table("metadata").update(update_data).eq("user_id", user_id).execute()
                
            else:
                # Create new metadata
                create_data = {
                    "user_id": user_id,
                    "urls_json": json.dumps(urls),
                    "sites_used": sites_used or 1
                }
                
                result = await self.async_client.table("metadata").insert(create_data).execute()
            
            if result.data:
                metadata = result.data[0]
                # Parse JSONB field
                if isinstance(metadata.get("urls_json"), str):
                    metadata["urls_json"] = json.loads(metadata["urls_json"])
                return metadata
            
            raise ValueError("Failed to update metadata")
            
        except Exception as e:
            logger.error(f"Failed to update metadata for {user_id}: {e}")
            raise
    
    async def get_user_urls(self, user_id: str) -> List[str]:
        """Get list of URLs for a user."""
        metadata = await self.get_user_metadata(user_id)
        if metadata and metadata.get("urls_json"):
            return metadata["urls_json"]
        return []
    
    async def add_user_urls(self, user_id: str, new_urls: List[str]) -> List[str]:
        """Add new URLs to user's existing URL list."""
        current_urls = await self.get_user_urls(user_id)
        updated_urls = list(set(current_urls + new_urls))  # Remove duplicates
        await self.update_user_metadata(user_id, updated_urls)
        return updated_urls
    
    async def get_user_stats(self, user_id: str) -> Dict:
        """Get user statistics."""
        metadata = await self.get_user_metadata(user_id)
        if metadata:
            return {
                "total_urls": len(metadata.get("urls_json", [])),
                "sites_used": metadata.get("sites_used", 0),
                "created_at": metadata.get("created_at"),
                "updated_at": metadata.get("updated_at")
            }
        return {"total_urls": 0, "sites_used": 0, "created_at": None, "updated_at": None}
    
    async def delete_user_data(self, user_id: str) -> bool:
        """Delete all user data (metadata will be cascade deleted)."""
        if not self.async_client:
            await self.initialize()
        
        try:
            # Delete user (metadata will be cascade deleted)
            result = await self.async_client.table("users").delete().eq("id", user_id).execute()
            logger.info(f"Deleted user data for {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete user data for {user_id}: {e}")
            return False
    
    async def close(self) -> None:
        """Close the async client."""
        if self.async_client:
            await self.async_client.close()
            self.async_client = None


# Global client instance
_supabase_client: Optional[SupabaseClient] = None


async def get_supabase_client() -> SupabaseClient:
    """Get or create the global Supabase client instance."""
    global _supabase_client
    
    if _supabase_client is None:
        _supabase_client = SupabaseClient()
        await _supabase_client.initialize()
    
    return _supabase_client


# Integration functions for crawler and embeddings
async def store_crawl_results(
    user_id: str, 
    urls: List[str], 
    chunks: List[Dict],
    sites_used: Optional[int] = None
) -> Dict:
    """
    Store crawl results in user's metadata.
    
    Args:
        user_id: User's UUID
        urls: List of crawled URLs
        chunks: List of text chunks from crawler
        sites_used: Number of sites used (optional)
        
    Returns:
        Updated metadata dict
    """
    try:
        # Skip if Supabase not configured
        if not os.getenv("SUPABASE_URL") or not os.getenv("SUPABASE_KEY"):
            logger.warning("Skipping store_crawl_results: Supabase not configured")
            return {"skipped": True, "reason": "supabase_not_configured"}

        client = await get_supabase_client()
        
        # Update user metadata with URLs
        metadata = await client.update_user_metadata(user_id, urls, sites_used)
        
        # Log crawl results
        logger.info(f"Stored crawl results for user {user_id}: {len(urls)} URLs, {len(chunks)} chunks")
        
        return metadata
    except Exception as e:
        logger.error(f"Failed to store crawl results for {user_id}: {e}")
        return {"error": str(e)}


async def get_user_crawl_history(user_id: str) -> List[str]:
    """Get user's crawl history (URLs)."""
    client = await get_supabase_client()
    return await client.get_user_urls(user_id)


async def track_user_usage(user_id: str, urls: List[str]) -> None:
    """Track user's usage by updating metadata."""
    client = await get_supabase_client()
    await client.add_user_urls(user_id, urls)


# Example usage and testing
async def test_supabase_client():
    """Test the Supabase client functionality."""
    try:
        client = await get_supabase_client()
        
        # Test user authentication (you'll need to create a test user first)
        # jwt_token, user_id = await client.authenticate_user("test@example.com", "password")
        
        # Test metadata operations
        test_user_id = str(uuid4())
        test_urls = ["https://example.com", "https://test.com"]
        
        # Update metadata
        metadata = await client.update_user_metadata(test_user_id, test_urls, sites_used=2)
        print(f"Created metadata: {metadata}")
        
        # Get metadata
        retrieved_metadata = await client.get_user_metadata(test_user_id)
        print(f"Retrieved metadata: {retrieved_metadata}")
        
        # Get stats
        stats = await client.get_user_stats(test_user_id)
        print(f"User stats: {stats}")
        
        # Clean up
        await client.delete_user_data(test_user_id)
        print("Test completed successfully")
        
    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    # Run test
    asyncio.run(test_supabase_client())
