from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Optional, Union
from urllib.parse import urlparse

import redis
from redis.asyncio import Redis
from redis.asyncio.connection import ConnectionPool
from redis.exceptions import ConnectionError, RedisError, TimeoutError

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Constants
MAX_SITES_PER_MONTH = 5
TTL_DAYS = 30
TTL_SECONDS = TTL_DAYS * 24 * 60 * 60  # 30 days in seconds
RETRY_ATTEMPTS = 3
RETRY_DELAY = 1  # seconds


class RedisClient:
    """Redis client with connection pooling and usage tracking."""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        
        # Fix Upstash Redis URL format (https:// -> rediss://)
        if self.redis_url.startswith("https://"):
            self.redis_url = self.redis_url.replace("https://", "rediss://")
        self.connection_pool: Optional[ConnectionPool] = None
        self.redis: Optional[Redis] = None
        self._initialized = False
        
        # Parse Redis URL for validation
        try:
            parsed_url = urlparse(self.redis_url)
            if not parsed_url.scheme or not parsed_url.hostname:
                raise ValueError("Invalid Redis URL format")
        except Exception as e:
            logger.error(f"Invalid Redis URL: {e}")
            raise
    
    async def initialize(self) -> None:
        """Initialize Redis connection with connection pool."""
        if self._initialized:
            return
        
        try:
            # Create connection pool
            self.connection_pool = ConnectionPool.from_url(
                self.redis_url,
                max_connections=20,
                retry_on_timeout=True,
                socket_keepalive=True,
                socket_keepalive_options={},
                health_check_interval=30
            )
            
            # Create Redis client
            self.redis = Redis(connection_pool=self.connection_pool)
            
            # Test connection
            await self._test_connection()
            
            self._initialized = True
            logger.info(f"Redis client initialized successfully with URL: {self.redis_url}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Redis client: {e}")
            raise
    
    async def _test_connection(self) -> None:
        """Test Redis connection with retries."""
        for attempt in range(RETRY_ATTEMPTS):
            try:
                await self.redis.ping()
                logger.info("Redis connection test successful")
                return
            except (ConnectionError, TimeoutError) as e:
                if attempt < RETRY_ATTEMPTS - 1:
                    logger.warning(f"Redis connection attempt {attempt + 1} failed: {e}. Retrying...")
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(f"Redis connection failed after {RETRY_ATTEMPTS} attempts: {e}")
                    raise
            except Exception as e:
                logger.error(f"Unexpected error testing Redis connection: {e}")
                raise
    
    async def _execute_with_retry(self, operation, *args, **kwargs):
        """Execute Redis operation with retry logic."""
        if not self.redis:
            await self.initialize()
        
        for attempt in range(RETRY_ATTEMPTS):
            try:
                return await operation(*args, **kwargs)
            except (ConnectionError, TimeoutError) as e:
                if attempt < RETRY_ATTEMPTS - 1:
                    logger.warning(f"Redis operation attempt {attempt + 1} failed: {e}. Retrying...")
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(f"Redis operation failed after {RETRY_ATTEMPTS} attempts: {e}")
                    raise
            except RedisError as e:
                logger.error(f"Redis error: {e}")
                raise
    
    def _get_sites_used_key(self, user_id: str) -> str:
        """Get Redis key for user's sites used counter."""
        return f"user_id:{user_id}:sites_used"
    
    def _get_monthly_reset_key(self, user_id: str) -> str:
        """Get Redis key for monthly reset tracking."""
        return f"user_id:{user_id}:monthly_reset"
    
    async def get_sites_used(self, user_id: str) -> int:
        """
        Get the number of sites used by a user this month.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            Number of sites used (default 0)
        """
        try:
            key = self._get_sites_used_key(user_id)
            result = await self._execute_with_retry(self.redis.get, key)
            
            if result is None:
                logger.info(f"No sites used data found for user {user_id}")
                return 0
            
            sites_used = int(result)
            logger.info(f"User {user_id} has used {sites_used} sites this month")
            return sites_used
            
        except Exception as e:
            logger.error(f"Failed to get sites used for user {user_id}: {e}")
            return 0
    
    async def increment_sites_used(self, user_id: str) -> bool:
        """
        Increment the sites used counter for a user.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            True if increment was successful (under limit), False if limit exceeded
        """
        try:
            sites_used_key = self._get_sites_used_key(user_id)
            monthly_reset_key = self._get_monthly_reset_key(user_id)
            
            # Check if monthly reset is needed
            await self._check_monthly_reset(user_id)
            
            # Get current count
            current_count = await self.get_sites_used(user_id)
            
            if current_count >= MAX_SITES_PER_MONTH:
                logger.warning(f"User {user_id} has reached monthly limit of {MAX_SITES_PER_MONTH} sites")
                return False
            
            # Increment counter
            new_count = await self._execute_with_retry(
                self.redis.incr, sites_used_key
            )
            
            # Set TTL if this is the first increment
            if new_count == 1:
                await self._execute_with_retry(
                    self.redis.expire, sites_used_key, TTL_SECONDS
                )
                logger.info(f"Set TTL for user {user_id} sites counter: {TTL_DAYS} days")
            
            logger.info(f"Incremented sites used for user {user_id}: {new_count}/{MAX_SITES_PER_MONTH}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to increment sites used for user {user_id}: {e}")
            return False
    
    async def set_monthly_reset(self, user_id: str) -> bool:
        """
        Schedule monthly reset for a user's sites counter.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            True if reset was scheduled successfully
        """
        try:
            sites_used_key = self._get_sites_used_key(user_id)
            monthly_reset_key = self._get_monthly_reset_key(user_id)
            
            # Set monthly reset timestamp
            current_time = int(time.time())
            await self._execute_with_retry(
                self.redis.set, monthly_reset_key, current_time, ex=TTL_SECONDS
            )
            
            # Reset sites counter
            await self._execute_with_retry(
                self.redis.set, sites_used_key, 0, ex=TTL_SECONDS
            )
            
            logger.info(f"Scheduled monthly reset for user {user_id} at {current_time}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to set monthly reset for user {user_id}: {e}")
            return False
    
    async def _check_monthly_reset(self, user_id: str) -> None:
        """Check if monthly reset is needed and perform it."""
        try:
            monthly_reset_key = self._get_monthly_reset_key(user_id)
            reset_timestamp = await self._execute_with_retry(
                self.redis.get, monthly_reset_key
            )
            
            if reset_timestamp is None:
                # No reset scheduled, schedule one
                await self.set_monthly_reset(user_id)
                return
            
            reset_time = int(reset_timestamp)
            current_time = int(time.time())
            
            # Check if 30 days have passed
            if current_time - reset_time >= TTL_SECONDS:
                logger.info(f"Monthly reset needed for user {user_id}")
                await self.set_monthly_reset(user_id)
            
        except Exception as e:
            logger.error(f"Failed to check monthly reset for user {user_id}: {e}")
    
    async def get_user_usage_info(self, user_id: str) -> dict:
        """
        Get comprehensive usage information for a user.
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            Dictionary with usage information
        """
        try:
            sites_used = await self.get_sites_used(user_id)
            remaining = max(0, MAX_SITES_PER_MONTH - sites_used)
            
            # Get TTL for sites counter
            sites_used_key = self._get_sites_used_key(user_id)
            ttl = await self._execute_with_retry(self.redis.ttl, sites_used_key)
            
            return {
                "user_id": user_id,
                "sites_used": sites_used,
                "sites_remaining": remaining,
                "monthly_limit": MAX_SITES_PER_MONTH,
                "ttl_seconds": ttl,
                "ttl_days": ttl // (24 * 60 * 60) if ttl > 0 else 0,
                "can_crawl": remaining > 0
            }
            
        except Exception as e:
            logger.error(f"Failed to get usage info for user {user_id}: {e}")
            return {
                "user_id": user_id,
                "sites_used": 0,
                "sites_remaining": MAX_SITES_PER_MONTH,
                "monthly_limit": MAX_SITES_PER_MONTH,
                "ttl_seconds": 0,
                "ttl_days": 0,
                "can_crawl": True
            }
    
    async def reset_user_usage(self, user_id: str) -> bool:
        """
        Manually reset user's usage (admin function).
        
        Args:
            user_id: User's unique identifier
            
        Returns:
            True if reset was successful
        """
        try:
            sites_used_key = self._get_sites_used_key(user_id)
            monthly_reset_key = self._get_monthly_reset_key(user_id)
            
            # Delete both keys
            await self._execute_with_retry(
                self.redis.delete, sites_used_key, monthly_reset_key
            )
            
            logger.info(f"Manually reset usage for user {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset usage for user {user_id}: {e}")
            return False
    
    async def get_connection_info(self) -> dict:
        """Get Redis connection information."""
        try:
            if not self.redis:
                return {"status": "not_initialized"}
            
            info = await self._execute_with_retry(self.redis.info)
            return {
                "status": "connected",
                "redis_version": info.get("redis_version"),
                "connected_clients": info.get("connected_clients"),
                "used_memory": info.get("used_memory_human"),
                "uptime": info.get("uptime_in_seconds")
            }
            
        except Exception as e:
            logger.error(f"Failed to get connection info: {e}")
            return {"status": "error", "error": str(e)}
    
    async def close(self) -> None:
        """Close Redis connection."""
        if self.redis:
            await self.redis.close()
            self.redis = None
        if self.connection_pool:
            await self.connection_pool.disconnect()
            self.connection_pool = None
        self._initialized = False
        logger.info("Redis client closed")


# Global client instance
_redis_client: Optional[RedisClient] = None


async def get_redis_client() -> RedisClient:
    """Get or create the global Redis client instance."""
    global _redis_client
    
    if _redis_client is None:
        _redis_client = RedisClient()
        await _redis_client.initialize()
    
    return _redis_client


# Integration functions for crawler and Supabase
async def check_user_crawl_limit(user_id: str) -> bool:
    """
    Check if user can crawl more sites (under monthly limit).
    
    Args:
        user_id: User's unique identifier
        
    Returns:
        True if user can crawl, False if limit exceeded
    """
    client = await get_redis_client()
    usage_info = await client.get_user_usage_info(user_id)
    return usage_info["can_crawl"]


async def track_crawl_usage(user_id: str, urls: List[str]) -> bool:
    """
    Track crawl usage for a user.
    
    Args:
        user_id: User's unique identifier
        urls: List of URLs being crawled
        
    Returns:
        True if tracking successful, False if limit exceeded
    """
    client = await get_redis_client()
    
    # Check if user can crawl
    if not await check_user_crawl_limit(user_id):
        logger.warning(f"User {user_id} has reached monthly crawl limit")
        return False
    
    # Increment usage
    success = await client.increment_sites_used(user_id)
    
    if success:
        logger.info(f"Tracked crawl usage for user {user_id}: {len(urls)} URLs")
    else:
        logger.warning(f"Failed to track crawl usage for user {user_id}: limit exceeded")
    
    return success


# Example usage and testing
async def test_redis_client():
    """Test the Redis client functionality."""
    try:
        client = await get_redis_client()
        
        # Test connection
        conn_info = await client.get_connection_info()
        print(f"Redis connection info: {conn_info}")
        
        # Test user operations
        test_user_id = "test_user_123"
        
        # Get initial usage
        sites_used = await client.get_sites_used(test_user_id)
        print(f"Initial sites used: {sites_used}")
        
        # Test increment
        for i in range(7):  # Try to exceed limit
            success = await client.increment_sites_used(test_user_id)
            current_usage = await client.get_sites_used(test_user_id)
            print(f"Increment {i+1}: success={success}, usage={current_usage}")
        
        # Get usage info
        usage_info = await client.get_user_usage_info(test_user_id)
        print(f"Usage info: {usage_info}")
        
        # Test monthly reset
        reset_success = await client.set_monthly_reset(test_user_id)
        print(f"Monthly reset: {reset_success}")
        
        # Clean up
        await client.reset_user_usage(test_user_id)
        print("Test completed successfully")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run test
    asyncio.run(test_redis_client())
