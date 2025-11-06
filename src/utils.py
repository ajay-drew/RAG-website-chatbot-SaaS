from __future__ import annotations

import logging
from typing import Optional

from urllib.parse import urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests


def _build_robots_url(target_url: str) -> Optional[str]:
    try:
        parsed = urlparse(target_url if "://" in target_url else f"http://{target_url}")
        if not parsed.netloc:
            return None
        robots_parsed = parsed._replace(path="/robots.txt", params="", query="", fragment="")
        return urlunparse(robots_parsed)
    except Exception:
        return None


def can_crawl(url: str) -> bool:
    """Return True if 'MyBot' is allowed to crawl the given URL based on robots.txt.

    - Fetches robots.txt using requests (custom UA, short timeout)
    - Parses rules with urllib.robotparser
    - Error handling:
        - If robots.txt is 404 → treat as allowed
        - For network errors or 5xx/4xx (except 404) → return False (be conservative)
    """
    robots_url = _build_robots_url(url)
    if not robots_url:
        return False

    headers = {"User-Agent": "MyBot"}
    try:
        resp = requests.get(robots_url, headers=headers, timeout=5)
    except Exception as exc:
        logging.debug("robots.txt fetch failed: %s", exc)
        return False

    if resp.status_code == 404:
        # No robots.txt → allowed
        rp = RobotFileParser()
        rp.parse([])
    elif 200 <= resp.status_code < 300:
        rp = RobotFileParser()
        try:
            rp.parse(resp.text.splitlines())
        except Exception as exc:
            logging.debug("robots.txt parse failed: %s", exc)
            return False
    else:
        # Non-success and not 404 → be conservative
        return False

    try:
        return rp.can_fetch("MyBot", url)
    except Exception as exc:
        logging.debug("robots check failed: %s", exc)
        return False


