import os
import pytest


@pytest.mark.e2e
def test_playwright_can_open_example_page(page):
    page.goto("https://example.com", wait_until="domcontentloaded")
    assert page.title(), "Page title should not be empty"


@pytest.mark.e2e
def test_frontend_dashboard_runs_locally():
    # Sanity import only; ensures module loads without side effects failing
    import importlib

    mod = importlib.import_module("frontend.dashboard")
    assert mod is not None

