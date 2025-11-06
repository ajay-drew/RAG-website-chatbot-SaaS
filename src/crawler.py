from __future__ import annotations

import re
import time
import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    import tiktoken  # type: ignore
    _HAS_TIKTOKEN = True
except Exception:
    _HAS_TIKTOKEN = False

from .utils import can_crawl


DEFAULT_TIMEOUT_SECONDS = 15
MAX_INPUT_URLS = 5
MAX_DEPTH = 3
MAX_PAGES = 50


@dataclass
class PageContent:
    url: str
    text: str
    metadata: Dict


def _is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _same_origin(a: str, b: str) -> bool:
    pa, pb = urlparse(a), urlparse(b)
    return (pa.scheme, pa.netloc) == (pb.scheme, pb.netloc)


async def _launch_browser(headless: bool = True):
    p = await async_playwright().start()
    browser = await p.chromium.launch(headless=headless, args=[
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--disable-extensions",
        "--disable-notifications",
        "--disable-logging",
        "--log-level=3",
    ])
    context = await browser.new_context(viewport={"width": 1280, "height": 1024})
    return p, browser, context


async def _fetch_html_page(page, url: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> Optional[str]:
    try:
        page.set_default_navigation_timeout(timeout * 1000)
        await page.goto(url, wait_until="load")
        # Some sites need additional idle time for JS-rendered content
        await page.wait_for_timeout(200)
        return await page.content()
    except Exception as exc:
        logging.debug("fetch failed for %s: %s", url, exc)
        return None


def _extract_text_links_metadata(html: str, base_url: str) -> Tuple[str, Set[str], Dict]:
    soup = BeautifulSoup(html, "html.parser")

    # Remove scripts/styles
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""
    meta_desc = ""
    md = soup.find("meta", attrs={"name": "description"})
    if md and md.get("content"):
        meta_desc = md["content"].strip()

    # Text
    text = soup.get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()

    # Links
    links: Set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        abs_url = urljoin(base_url, href)
        if _is_valid_url(abs_url):
            links.add(abs_url)

    metadata = {
        "url": base_url,
        "title": title,
        "description": meta_desc,
    }
    return text, links, metadata


def _get_text_splitter() -> RecursiveCharacterTextSplitter:
    # Use token-based splitting if tiktoken is available
    if _HAS_TIKTOKEN:
        return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="gpt-4o-mini",  # encoder only; safe default
            chunk_size=500,
            chunk_overlap=50,
        )
    # Fallback to character sizes approximating 500 tokens
    return RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=2000,
        chunk_overlap=200,
    )


def _chunk_text(text: str, metadata: Dict) -> List[Dict]:
    splitter = _get_text_splitter()
    chunks = splitter.split_text(text)
    results: List[Dict] = []
    for idx, chunk in enumerate(chunks):
        md = dict(metadata)
        md["chunk_index"] = idx
        md["chunk_count"] = len(chunks)
        results.append({"text": chunk, "metadata": md})
    return results


async def crawl(urls: Iterable[str], max_depth: int = MAX_DEPTH, max_pages: int = MAX_PAGES, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> List[Dict]:
    # Validate inputs
    unique_urls = [u for u in dict.fromkeys(urls)]  # preserves order, de-duplicates
    if len(unique_urls) == 0:
        raise ValueError("At least one URL is required")
    if len(unique_urls) > MAX_INPUT_URLS:
        raise ValueError(f"At most {MAX_INPUT_URLS} URLs are allowed; received {len(unique_urls)}")

    results: List[Dict] = []
    visited: Set[str] = set()

    # Prepare queue with (url, depth, seed_origin)
    queue: deque[Tuple[str, int, str]] = deque()
    for u in unique_urls:
        if not _is_valid_url(u):
            continue
        if not can_crawl(u):
            logging.info("robots disallow: %s", u)
            continue
        queue.append((u, 0, urlparse(u).netloc))

    if not queue:
        return results

    p, browser, context = await _launch_browser(headless=True)
    try:
        page = await context.new_page()
        while queue and len(visited) < max_pages:
            url, depth, seed_origin = queue.popleft()
            if url in visited:
                continue
            visited.add(url)

            if depth > max_depth:
                continue

            if not can_crawl(url):
                logging.info("robots disallow: %s", url)
                continue

            html = await _fetch_html_page(page, url, timeout=timeout)
            if not html:
                continue

            text, links, metadata = _extract_text_links_metadata(html, url)
            for chunk in _chunk_text(text, metadata):
                results.append(chunk)

            # Enqueue child links (same origin only)
            if depth < max_depth:
                for link in links:
                    if link in visited:
                        continue
                    if urlparse(link).netloc != seed_origin:
                        continue
                    if not _is_valid_url(link):
                        continue
                    queue.append((link, depth + 1, seed_origin))

            if len(visited) >= max_pages:
                break
    finally:
        try:
            await context.close()
        except Exception:
            pass
        try:
            await browser.close()
        except Exception:
            pass
        try:
            await p.stop()
        except Exception:
            pass

    return results


# LangChain agent scaffolding (optional): requires an LLM passed by the caller
@tool
def tool_check_robots(url: str) -> bool:
    """Return True if MyBot is allowed to crawl the URL according to robots.txt."""
    return can_crawl(url)


@tool
def tool_fetch_page(url: str) -> str:
    """Fetch page HTML with headless browser (Playwright). Returns empty string on failure."""
    import asyncio as _asyncio
    async def _run() -> str:
        p, browser, context = await _launch_browser(headless=True)
        try:
            page = await context.new_page()
            html = await _fetch_html_page(page, url)
            return html or ""
        finally:
            try:
                await context.close()
            except Exception:
                pass
            try:
                await browser.close()
            except Exception:
                pass
            try:
                await p.stop()
            except Exception:
                pass
    try:
        loop = _asyncio.get_running_loop()
        # If we're already in an event loop, run as a task and block until done
        return loop.run_until_complete(_run())  # type: ignore
    except RuntimeError:
        return _asyncio.run(_run())


@tool
def tool_extract(url_and_html: Tuple[str, str]) -> Tuple[str, List[str], Dict]:
    """Extract text, links, and metadata from (url, html)."""
    url, html = url_and_html
    text, links, metadata = _extract_text_links_metadata(html, url)
    return text, list(links), metadata


@tool
def tool_chunk(text_and_meta: Tuple[str, Dict]) -> List[Dict]:
    """Chunk text into ~500-token pieces with metadata."""
    text, md = text_and_meta
    return _chunk_text(text, md)


def create_crawler_agent(llm) -> AgentExecutor:
    """Create a LangChain ReAct agent exposing crawl tools.

    The caller must provide an LLM compatible with LangChain (e.g., ChatOpenAI)."""
    tools = [tool_check_robots, tool_fetch_page, tool_extract, tool_chunk]
    instructions = (
        "You are a helpful crawling agent. Given URLs, first check robots, fetch pages, "
        "extract text and links, and chunk the text. Keep within the domain, depth<=3, "
        "and at most 50 pages."
    )
    agent = create_react_agent(llm=llm, tools=tools, state_modifier=instructions)
    return AgentExecutor(agent=agent, tools=tools)


