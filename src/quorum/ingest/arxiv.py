"""arXiv fetcher.

Keyless Atom API at export.arxiv.org/api/query (confirmed live 2026-06-27). We
query each (category, query) pair with `cat:CODE AND all:QUERY`, paginate to the
cap, and parse the Atom feed with stdlib xml.etree using the Atom namespace.
Title and summary become title and abstract. external_id is the arXiv id with its
version suffix. Per-item license terms vary; we tag `license="arxiv"` and the
later license review covers this.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from xml.etree import ElementTree as ET

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .openalex import RawDoc

BASE_URL = "https://export.arxiv.org/api/query"
PAGE_SIZE = 100
ATOM = "{http://www.w3.org/2005/Atom}"


def _strip_arxiv_id(url: str) -> str:
    # http://arxiv.org/abs/2012.12829v1 -> 2012.12829v1
    return url.rsplit("/abs/", 1)[-1]


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=3, max=30))
def _get(client: httpx.Client, params: dict) -> str:
    resp = client.get(BASE_URL, params=params, timeout=60.0)
    resp.raise_for_status()
    return resp.text


def _parse_feed(xml_text: str, fetched_at: datetime) -> list[RawDoc]:
    root = ET.fromstring(xml_text)
    docs: list[RawDoc] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = (entry.findtext(f"{ATOM}id") or "").strip()
        title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        summary = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
        if not raw_id or not summary:
            continue
        docs.append(
            RawDoc(
                source="arxiv",
                external_id=_strip_arxiv_id(raw_id),
                doi=None,
                title=title,
                abstract=summary,
                license="arxiv",
                published=_parse_date(entry.findtext(f"{ATOM}published")),
                fetched_at=fetched_at,
            )
        )
    return docs


def fetch_arxiv(categories: list[str], queries: list[str], cap: int) -> list[RawDoc]:
    """Fetch up to `cap` results for each (category, query) pair."""
    fetched_at = datetime.now(timezone.utc)
    docs: list[RawDoc] = []
    with httpx.Client() as client:
        for category in categories:
            for query in queries:
                search = f"cat:{category} AND all:{query}"
                start = 0
                got = 0
                while got < cap:
                    params = {
                        "search_query": search,
                        "start": start,
                        "max_results": min(PAGE_SIZE, cap - got),
                    }
                    xml_text = _get(client, params)
                    batch = _parse_feed(xml_text, fetched_at)
                    if not batch:
                        break
                    docs.extend(batch)
                    got += len(batch)
                    start += len(batch)
                    # arXiv asks for a few seconds between calls.
                    time.sleep(3)
    return docs
