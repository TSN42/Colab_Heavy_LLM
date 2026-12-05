"""API-key-free web search (via ddgs) and webpage text extraction for LLM grounding."""

from __future__ import annotations

import inspect
import re
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

WEB_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for up-to-date facts, documentation, news, or verification. "
                "Use concise, specific search queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (1-8, default 5).",
                    },
                    "timelimit": {
                        "type": "string",
                        "enum": ["", "d", "w", "m", "y"],
                        "description": "Optional freshness filter: d=day, w=week, m=month, y=year.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "Fetch and extract the readable main text of a specific webpage URL returned by web_search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full http(s) URL to read.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 6000).",
                    },
                },
                "required": ["url"],
            },
        },
    },
]


@dataclass(frozen=True)
class WebSearchResult:
    """Single normalized web search result."""

    title: str
    url: str
    snippet: str
    date: str = ""


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_readable_text(html: str, max_chars: int = 6000) -> str:
    """Extract readable main text from raw HTML using BeautifulSoup (with regex fallback)."""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav", "aside"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = main.get_text(separator="\n")
    except ImportError:
        stripped = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "\n", stripped)

    cleaned = _clean_whitespace(text)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip() + "\n...[truncated]"
    return cleaned


def is_safe_public_url(url: str) -> bool:
    """Guard against non-HTTP schemes or obvious localhost/metadata targets."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    blocked_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "169.254.169.254", "metadata.google.internal"}
    if host in blocked_hosts or host.startswith("127.") or host.startswith("10.") or host.startswith("192.168."):
        return False
    return True


class WebSearchClient:
    """Resilient, API-key-free web search and page fetcher powered by `ddgs` + `httpx`."""

    def __init__(
        self,
        region: str = "jp-jp",
        safesearch: str = "moderate",
        timeout: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        self.region = region
        self.safesearch = safesearch
        self.timeout = timeout
        self.max_retries = max_retries

    def _import_ddgs(self) -> Any:
        try:
            from ddgs import DDGS  # type: ignore

            return DDGS
        except ImportError:
            # Backward compatibility if older duckduckgo_search is installed
            from duckduckgo_search import DDGS  # type: ignore

            return DDGS

    def search(
        self,
        query: str,
        max_results: int = 5,
        timelimit: Optional[str] = None,
        region: Optional[str] = None,
    ) -> list[WebSearchResult]:
        """Execute a web search and return normalized results."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        max_res = max(1, min(int(max_results), 8))
        active_region = region or self.region
        active_timelimit = timelimit if timelimit in {"d", "w", "m", "y"} else None

        ddgs_cls = self._import_ddgs()
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                with ddgs_cls(timeout=self.timeout) as client:
                    sig = inspect.signature(client.text)
                    kwargs: dict[str, Any] = {
                        "region": active_region,
                        "safesearch": self.safesearch,
                        "max_results": max_res,
                    }
                    if active_timelimit:
                        kwargs["timelimit"] = active_timelimit

                    # Support both `ddgs` (query=) and older `duckduckgo-search` (keywords=)
                    if "query" in sig.parameters:
                        raw_items = list(client.text(query=cleaned_query, **kwargs))
                    elif "keywords" in sig.parameters:
                        raw_items = list(client.text(keywords=cleaned_query, **kwargs))
                    else:
                        raw_items = list(client.text(cleaned_query, **kwargs))

                results: list[WebSearchResult] = []
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title", "")).strip()
                    url = str(item.get("href") or item.get("url") or "").strip()
                    snippet = str(item.get("body") or item.get("snippet") or "").strip()
                    date = str(item.get("date", "")).strip()
                    if url:
                        results.append(WebSearchResult(title=title or url, url=url, snippet=snippet, date=date))
                return results
            except Exception as exc:  # noqa: BLE001 - network / rate-limit errors vary by backend
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.2 * (attempt + 1))

        raise RuntimeError(f"Web search failed after retries: {last_err}")

    def fetch_webpage(self, url: str, max_chars: int = 6000) -> str:
        """Fetch a public webpage and return cleaned text."""
        if not is_safe_public_url(url):
            return f"Error: URL rejected by safety filter ({url})."

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        }
        try:
            import httpx

            with httpx.Client(follow_redirects=True, timeout=self.timeout, headers=headers) as client:
                resp = client.get(url)
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "").lower()
                if "text/html" in content_type or "application/xhtml" in content_type:
                    return extract_readable_text(resp.text, max_chars=max_chars)
                if "text/" in content_type or "application/json" in content_type:
                    text = resp.text.strip()
                    return text[:max_chars] + ("\n...[truncated]" if len(text) > max_chars else "")
                return f"Unsupported content-type: {content_type}"
        except Exception as exc:  # noqa: BLE001
            return f"Failed to fetch {url}: {exc}"


def format_search_results_markdown(query: str, results: list[WebSearchResult]) -> str:
    """Format search results cleanly for LLM context injection or tool output."""
    if not results:
        return f"No web search results found for query: {query}"

    lines = [f"Web search results for: {query}"]
    for idx, res in enumerate(results, start=1):
        date_part = f" ({res.date})" if res.date else ""
        lines.append(f"[{idx}] {res.title}{date_part}\nURL: {res.url}\nSnippet: {res.snippet}")
    return "\n\n".join(lines)
