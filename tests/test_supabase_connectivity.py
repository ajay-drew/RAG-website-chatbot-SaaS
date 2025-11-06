import os
import pytest


SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")


@pytest.mark.supabase
@pytest.mark.asyncio
@pytest.mark.skipif(not (SUPABASE_URL and SUPABASE_KEY), reason="Supabase credentials not set")
async def test_supabase_health_and_tables():
    from src.supabase_client import get_supabase_client

    client = await get_supabase_client()
    assert client is not None

    # Smoke call: ensure we can list tables or query a known table
    # Here we just verify the client has a postgrest attribute
    assert hasattr(client, "postgrest")

