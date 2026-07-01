"""OpenAlex fetcher.

Auth (confirmed live 2026-06-27): the API key is passed as the `api_key` query
parameter. Data is CC0. We require abstracts at the API level
(`has_abstract:true`) and reconstruct plaintext from `abstract_inverted_index`.
Cursor pagination walks each query to the per-query cap with polite backoff,
staying under the documented ~10 req/s limit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timezone

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

BASE_URL = "https://api.openalex.org/works"
SELECT_FIELDS = "id,doi,title,abstract_inverted_index,publication_date"
PAGE_SIZE = 100

# OpenAlex polite-pool contact. Read from the environment so no personal address
# is committed; the neutral default keeps the polite-pool behavior offline.
MAILTO_ENV = "QUORUM_OPENALEX_MAILTO"
DEFAULT_MAILTO = "rkendev@users.noreply.github.com"


@dataclass
class RawDoc:
    source: str
    external_id: str
    doi: str | None
    title: str
    abstract: str
    license: str
    published: date | None
    fetched_at: datetime


def reconstruct_abstract(inv: dict) -> str:
    """Rebuild plaintext from an OpenAlex abstract_inverted_index."""
    if not inv:
        return ""
    positions = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in positions)


def _strip_openalex_id(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def _normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    return doi.replace("https://doi.org/", "").lower()


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=1, max=30))
def _get(client: httpx.Client, params: dict) -> dict:
    resp = client.get(BASE_URL, params=params, timeout=60.0)
    resp.raise_for_status()
    return resp.json()


def fetch_query(
    client: httpx.Client,
    api_key: str,
    query: str,
    base_filter: str,
    cap: int,
) -> list[RawDoc]:
    """Cursor-paginate one search query up to `cap` abstract-bearing works."""
    filters = base_filter.strip()
    filters = f"{filters},has_abstract:true" if filters else "has_abstract:true"
    fetched_at = datetime.now(timezone.utc)
    docs: list[RawDoc] = []
    cursor = "*"
    while cursor and len(docs) < cap:
        params = {
            "search": query,
            "filter": filters,
            "select": SELECT_FIELDS,
            "per-page": min(PAGE_SIZE, cap - len(docs)),
            "cursor": cursor,
            "api_key": api_key,
        }
        payload = _get(client, params)
        for work in payload.get("results", []):
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            if not abstract.strip():
                continue
            docs.append(
                RawDoc(
                    source="openalex",
                    external_id=_strip_openalex_id(work["id"]),
                    doi=_normalize_doi(work.get("doi")),
                    title=(work.get("title") or "").strip(),
                    abstract=abstract,
                    license="CC0",
                    published=_parse_date(work.get("publication_date")),
                    fetched_at=fetched_at,
                )
            )
            if len(docs) >= cap:
                break
        cursor = payload.get("meta", {}).get("next_cursor")
    return docs


def fetch_openalex(api_key: str, queries: list[str], base_filter: str, cap: int) -> list[RawDoc]:
    docs: list[RawDoc] = []
    mailto = os.environ.get(MAILTO_ENV) or DEFAULT_MAILTO
    headers = {"User-Agent": f"quorum/0.1 (mailto:{mailto})"}
    with httpx.Client(headers=headers) as client:
        for query in queries:
            docs.extend(fetch_query(client, api_key, query, base_filter, cap))
    return docs
