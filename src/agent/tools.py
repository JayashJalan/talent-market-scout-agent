from __future__ import annotations

import re
from typing import Optional

import httpx
from langchain_core.tools import tool
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from .config import get_settings
from .models import Posting


class AdzunaError(Exception):
    pass


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


def _get_page(client: httpx.Client, country: str, page: int, params: dict) -> dict:
    """Ek page fetch, 429/5xx/timeout pe exponential backoff ke saath."""
    s = get_settings()
    url = f"{s.adzuna.base_url}/{country}/search/{page}"
    for attempt in Retrying(
        stop=stop_after_attempt(s.adzuna.max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception(_retryable),
        reraise=True,
    ):
        with attempt:
            r = client.get(url, params=params)
            r.raise_for_status()
            return r.json()


def _norm(text: Optional[str]) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """Same id, ya same (title, company, city) wali repeats hatao."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    out: list[Posting] = []
    for p in postings:
        city = p.location_area[-1] if p.location_area else ""
        key = (_norm(p.title), _norm(p.company), _norm(city))
        if p.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        out.append(p)
    return out


def fetch_postings(
    title: str,
    country: str,
    where: Optional[str] = None,
    max_days_old: Optional[int] = None,
    max_pages: Optional[int] = None,
) -> tuple[list[Posting], Optional[int], list[str]]:
    """Returns (postings, total_available_on_adzuna, errors). Kabhi crash nahi karta."""
    s = get_settings()
    country = country.lower().strip()
    if country not in s.adzuna.supported_countries:
        raise AdzunaError(
            f"Country '{country}' not supported. Supported: {', '.join(s.adzuna.supported_countries)}"
        )

    per_page = s.search.results_per_page
    pages = max_pages or s.search.max_pages
    params = {
        "app_id": s.adzuna_app_id,
        "app_key": s.adzuna_app_key,
        "results_per_page": per_page,
        "what": title,
        "max_days_old": max_days_old or s.search.default_max_days_old,
        "sort_by": "date",
    }
    if where:
        params["where"] = where

    out: list[Posting] = []
    errors: list[str] = []
    total: Optional[int] = None
    skipped = 0

    with httpx.Client(timeout=s.adzuna.timeout_s) as client:
        for page in range(1, pages + 1):
            try:
                data = _get_page(client, country, page, params)
            except (httpx.HTTPError, ValueError) as e:
                # sirf exception type log karo, URL me app_key hoti hai
                errors.append(f"Adzuna page {page} failed ({type(e).__name__}); continuing with {len(out)} postings")
                break
            total = data.get("count", total)
            results = data.get("results", [])
            for raw in results:
                try:
                    out.append(Posting.from_adzuna(raw))
                except (KeyError, ValueError, TypeError):
                    skipped += 1
            if len(results) < per_page or (total is not None and page * per_page >= total):
                break

    if skipped:
        errors.append(f"Skipped {skipped} malformed postings")
    return out, total, errors


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    country: str,
    where: Optional[str] = None,
    max_days_old: Optional[int] = None,
) -> tuple[str, list[dict]]:
    """Search real, currently open job postings on the Adzuna jobs API.

    Call once per job-title variant you want to cover.

    Args:
        title: Job title or keywords to search, e.g. "data analyst".
        country: Lowercase ISO-3166 alpha-2 country code of the job market.
        where: City, state or region to restrict to. Omit to search the whole country.
        max_days_old: Only return postings published within this many days.
    """
    try:
        postings, total, errors = fetch_postings(title, country, where, max_days_old)
    except AdzunaError as e:
        return f"ERROR: {e}", []
    postings = dedupe_postings(postings)
    summary = (
        f"Fetched {len(postings)} unique postings for '{title}'"
        f" in {where or 'all of ' + country} ({country}). Total available: {total}."
    )
    if errors:
        summary += " Issues: " + "; ".join(errors)
    return summary, [p.model_dump(mode="json") for p in postings]