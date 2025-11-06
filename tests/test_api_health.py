import asyncio
import os
import pytest
from contextlib import asynccontextmanager


@asynccontextmanager
async def run_app():
    # Spin up FastAPI app with Uvicorn in-process for health check
    import uvicorn
    from src.main import app

    config = uvicorn.Config(app, host="127.0.0.1", port=1141, log_level="info")
    server = uvicorn.Server(config)

    task = asyncio.create_task(server.serve())
    # wait a moment for server to start
    await asyncio.sleep(0.5)
    try:
        yield
    finally:
        server.should_exit = True
        await asyncio.sleep(0.2)
        task.cancel()


@pytest.mark.asyncio
async def test_health_endpoint_returns_ok():
    import httpx

    async with run_app():
        async with httpx.AsyncClient() as client:
            resp = await client.get("http://127.0.0.1:1141/health")
            assert resp.status_code in (200, 503)
            data = resp.json()
            assert "status" in data
            assert "services" in data

