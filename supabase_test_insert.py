import os
import sys
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from supabase import Client, create_client


def get_env(name: str, required: bool = True, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        print(f"ERROR: Missing required environment variable: {name}")
        return None
    return value


def main() -> int:
    load_dotenv()

    supabase_url = get_env("SUPABASE_URL")
    supabase_key = get_env("SUPABASE_KEY")
    if not supabase_url or not supabase_key:
        return 1

    table_name = os.getenv("SUPABASE_TEST_TABLE", "test_events")
    schema_name = os.getenv("SUPABASE_SCHEMA", "public")

    try:
        client: Client = create_client(supabase_url, supabase_key)
    except Exception as e:
        print(f"ERROR: Failed to create Supabase client: {e}")
        return 1

    test_row = {
        "id": str(uuid.uuid4()),
        "message": "Hello from supabase_test_insert.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "script",
    }

    try:
        # Prefer explicit schema selection via PostgREST to avoid PGRST205
        response = client.postgrest.schema(schema_name).from_(table_name).insert(test_row).execute()
    except Exception as e:
        print(f"ERROR: Insert failed: {e}")
        return 1

    print("Insert succeeded.")
    # The Supabase Python client returns a Structured result; show data if present
    try:
        data = getattr(response, "data", None)
        print("Returned rows:", data if data is not None else response)
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    sys.exit(main())


