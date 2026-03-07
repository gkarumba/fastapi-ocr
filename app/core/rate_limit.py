"""
Rate limiting module using Redis sliding window algorithm.
Prevents API abuse by limiting requests per time window per client.
"""

import time
from typing import Optional
from dataclasses import dataclass

import redis.asyncio as redis
from fastapi import Request, HTTPException, status

from app.config import settings


@dataclass
class RateLimitInfo:
    """Information about current rate limit status."""

    allowed: bool  # Whether this request is allowed
    remaining: int  # Requests remaining in window
    reset_time: int  # Unix timestamp when limit resets
    limit: int  # Total requests allowed per window
    window: int  # Window size in seconds


class RateLimiter:
    """
    Sliding window rate limiter using Redis.

    Algorithm: Track each request timestamp in a Redis sorted set.
    Before allowing request, count how many requests in last N seconds.
    If count >= limit, reject. Otherwise, allow and record timestamp.

    Advantages over fixed window:
    - No burst at window boundaries (e.g., 100 requests at 00:59 and 100 at 01:01)
    - Smooth distribution of requests

    Redis Data Structure:
    Key: "rate_limit:{client_id}:{endpoint}"
    Type: Sorted Set (ZSET)
    - Score: Unix timestamp (for range queries)
    - Member: Unique request ID (timestamp + random suffix)
    """

    def __init__(
        self,
        requests: int = 100,  # Default: 100 requests
        window: int = 60,  # Default: per 60 seconds
        redis_url: Optional[str] = None,
    ):
        self.requests = requests
        self.window = window
        self.redis_url = redis_url or str(settings.redis_url)
        self._redis: Optional[redis.Redis] = None

    async def _get_redis(self) -> redis.Redis:
        """Lazy initialization of Redis connection."""
        if self._redis is None:
            self._redis = await redis.from_url(
                self.redis_url, encoding="utf-8", decode_responses=True
            )
        return self._redis

    def _get_key(self, identifier: str, endpoint: Optional[str] = None) -> str:
        """
        Generate Redis key for this client.

        Args:
            identifier: Usually IP address or user ID
            endpoint: Specific endpoint (None for global limit)

        Returns:
            Redis key string
        """
        if endpoint:
            return f"rate_limit:{identifier}:{endpoint}"
        return f"rate_limit:{identifier}"

    async def is_allowed(
        self, identifier: str, endpoint: Optional[str] = None
    ) -> RateLimitInfo:
        """
        Check if request should be allowed under rate limit.

        Args:
            identifier: Who is making the request (IP or user ID)
            endpoint: Which endpoint they're accessing

        Returns:
            RateLimitInfo with allowance status and metadata
        """
        redis_conn = await self._get_redis()
        key = self._get_key(identifier, endpoint)
        now = time.time()
        window_start = now - self.window

        # Use Redis pipeline for atomic operations
        pipe = redis_conn.pipeline()

        # Step 1: Remove old entries outside the window
        # ZREMRANGEBYSCORE key -inf (window_start
        pipe.zremrangebyscore(key, 0, window_start)

        # Step 2: Count current entries in window
        # ZCARD key (after removal)
        pipe.zcard(key)

        # Step 3: Add current request (tentative)
        # We'll remove it if over limit, but this ensures accurate timing
        request_id = f"{now}:{id(object())}"  # Unique ID
        pipe.zadd(key, {request_id: now})

        # Step 4: Set expiry on the key (auto-cleanup)
        pipe.expire(key, self.window)

        # Execute all commands atomically
        _, current_count, _, _ = await pipe.execute()

        # Check if over limit (current_count includes the request we just added)
        if current_count > self.requests:
            # Over limit! Remove the request we just added
            await redis_conn.zrem(key, request_id)

            # Get when the oldest request in window will expire
            oldest = await redis_conn.zrange(key, 0, 0, withscores=True)
            reset_time = (
                int(oldest[0][1]) + self.window if oldest else int(now) + self.window
            )

            return RateLimitInfo(
                allowed=False,
                remaining=0,
                reset_time=reset_time,
                limit=self.requests,
                window=self.window,
            )

        # Request allowed
        remaining = self.requests - current_count
        reset_time = int(now) + self.window

        return RateLimitInfo(
            allowed=True,
            remaining=remaining,
            reset_time=reset_time,
            limit=self.requests,
            window=self.window,
        )

    async def check(self, request: Request) -> None:
        """
        FastAPI dependency for rate limiting.

        Usage:
            @app.get("/api/data")
            async def get_data(rate_limit: None = Depends(limiter.check)):
                return {"data": "sensitive"}

        Automatically extracts client IP from request.

        Args:
            request: FastAPI Request object

        Raises:
            HTTPException: 429 Too Many Requests if limit exceeded
        """
        # Extract client identifier (IP address or API key)
        identifier = self._get_client_identifier(request)

        # Check rate limit
        info = await self.is_allowed(identifier, endpoint=request.url.path)

        if not info.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error": "Rate limit exceeded",
                    "retry_after": info.reset_time - int(time.time()),
                    "limit": info.limit,
                    "window": info.window,
                },
                headers={
                    "X-RateLimit-Limit": str(info.limit),
                    "X-RateLimit-Remaining": str(info.remaining),
                    "X-RateLimit-Reset": str(info.reset_time),
                    "Retry-After": str(info.reset_time - int(time.time())),
                },
            )

        # Store info in request state for logging/metrics
        request.state.rate_limit = info

    def _get_client_identifier(self, request: Request) -> str:
        """
        Extract unique identifier for client from request.

        Priority:
        1. X-API-Key header (for API key auth)
        2. X-Forwarded-For (real IP behind proxy)
        3. X-Real-IP (alternative proxy header)
        4. request.client.host (direct connection)

        Args:
            request: FastAPI Request object

        Returns:
            String identifier for rate limiting
        """
        # Check for API key first (more specific than IP)
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return f"apikey:{api_key}"

        # Get IP address (handle proxies)
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            # X-Forwarded-For can be: client, proxy1, proxy2
            # First IP is the original client
            return forwarded.split(",")[0].strip()

        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip

        # Direct connection
        if request.client:
            return str(request.client.host)

        # Fallback (shouldn't happen)
        return "unknown"

    async def get_limit_info(
        self, identifier: str, endpoint: Optional[str] = None
    ) -> RateLimitInfo:
        """
        Get current rate limit status without consuming a request.
        Useful for headers on every response.
        """
        redis_conn = await self._get_redis()
        key = self._get_key(identifier, endpoint)
        now = time.time()
        window_start = now - self.window

        # Clean old entries
        await redis_conn.zremrangebyscore(key, 0, window_start)

        # Count current
        current = await redis_conn.zcard(key)
        remaining = max(0, self.requests - current)

        # Calculate reset time
        oldest = await redis_conn.zrange(key, 0, 0, withscores=True)
        reset_time = (
            int(oldest[0][1]) + self.window if oldest else int(now) + self.window
        )

        return RateLimitInfo(
            allowed=remaining > 0,
            remaining=remaining,
            reset_time=reset_time,
            limit=self.requests,
            window=self.window,
        )


class UserRateLimiter(RateLimiter):
    """
    Rate limiter that uses authenticated user ID instead of IP.
    More fair for users behind NAT (same IP, different users).
    """

    async def check_for_user(self, user_id: str, request: Request) -> None:
        """Check limit using user ID."""
        info = await self.is_allowed(f"user:{user_id}", endpoint=request.url.path)

        if not info.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="API quota exceeded for your account",
                headers={"Retry-After": str(info.reset_time - int(time.time()))},
            )


# Pre-configured limiters for different use cases

# Strict: 10 requests per minute (for expensive operations)
strict_limiter = RateLimiter(requests=10, window=60)

# Standard: 100 requests per minute (default API usage)
standard_limiter = RateLimiter(requests=100, window=60)

# Lenient: 1000 requests per minute (for authenticated users)
lenient_limiter = RateLimiter(requests=1000, window=60)

# Upload specific: 5 uploads per minute (OCR is expensive)
upload_limiter = RateLimiter(requests=5, window=60)
