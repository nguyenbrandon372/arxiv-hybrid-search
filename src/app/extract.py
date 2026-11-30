"""Extract stage: fetch arXiv CS papers via the Atom API with rate limiting and raw caching."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.models import RawPaper

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_ARXIV_VERSION_RE = re.compile(r"^(?P<base>.+?)(?P<version>v\d+)$")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class RateLimiter:
    """Simple monotonic rate limiter enforcing a minimum interval between calls."""

    def __init__(
        self,
        min_interval_seconds: float = 3.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative")
        self.min_interval_seconds = min_interval_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._last_request_at: float | None = None

    def wait(self) -> float:
        """Sleep if needed to satisfy the minimum interval. Returns actual slept seconds."""
        now = self._clock()
        slept = 0.0
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0:
                self._sleeper(remaining)
                slept = remaining
                now = self._clock()
        self._last_request_at = now
        return slept


@dataclass(slots=True)
class ExtractResult:
    """Output of an extraction run."""

    query: str
    papers: list[RawPaper]
    cache_dir: Path | None
    pages_fetched: int


def parse_arxiv_id(raw_id: str) -> tuple[str, str | None]:
    """Split an arXiv entry URL/ID into (base_id, version)."""
    cleaned = raw_id.strip()
    if "/abs/" in cleaned:
        cleaned = cleaned.split("/abs/", maxsplit=1)[1]
    elif "/" in cleaned and cleaned.startswith("http"):
        cleaned = cleaned.rsplit("/", maxsplit=1)[-1]

    match = _ARXIV_VERSION_RE.match(cleaned)
    if match:
        return match.group("base"), match.group("version")
    return cleaned, None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def parse_arxiv_atom_xml(xml_text: str) -> list[RawPaper]:
    """Parse an arXiv Atom XML response into normalized RawPaper records."""
    root = ET.fromstring(xml_text)
    papers: list[RawPaper] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_entry_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
        if not raw_entry_id:
            continue

        source_id, source_version = parse_arxiv_id(raw_entry_id)
        title = entry.findtext("atom:title", default="", namespaces=ATOM_NS).strip()
        abstract = entry.findtext("atom:summary", default="", namespaces=ATOM_NS).strip()

        authors = [
            name.text.strip()
            for name in entry.findall("atom:author/atom:name", ATOM_NS)
            if name.text and name.text.strip()
        ]
        categories = [
            cat.attrib["term"].strip()
            for cat in entry.findall("atom:category", ATOM_NS)
            if cat.attrib.get("term")
        ]

        published_at = _parse_iso_datetime(
            entry.findtext("atom:published", default="", namespaces=ATOM_NS)
        )
        updated_at = _parse_iso_datetime(
            entry.findtext("atom:updated", default="", namespaces=ATOM_NS)
        )

        abs_url = raw_entry_id
        pdf_url: str | None = None
        for link in entry.findall("atom:link", ATOM_NS):
            href = link.attrib.get("href")
            if not href:
                continue
            rel = link.attrib.get("rel", "")
            link_title = link.attrib.get("title", "")
            link_type = link.attrib.get("type", "")
            if rel == "alternate":
                abs_url = href
            elif link_title == "pdf" or link_type == "application/pdf":
                pdf_url = href

        primary_category_el = entry.find("arxiv:primary_category", ATOM_NS)
        primary_category = (
            primary_category_el.attrib.get("term") if primary_category_el is not None else None
        )
        comment = entry.findtext("arxiv:comment", default="", namespaces=ATOM_NS).strip() or None
        journal_ref = (
            entry.findtext("arxiv:journal_ref", default="", namespaces=ATOM_NS).strip() or None
        )
        doi = entry.findtext("arxiv:doi", default="", namespaces=ATOM_NS).strip() or None

        metadata: dict[str, object] = {}
        if source_version:
            metadata["arxiv_version"] = source_version
        if primary_category:
            metadata["primary_category"] = primary_category
        if comment:
            metadata["comment"] = comment
        if journal_ref:
            metadata["journal_ref"] = journal_ref
        if doi:
            metadata["doi"] = doi

        papers.append(
            RawPaper(
                source="arxiv",
                source_id=source_id,
                source_version=source_version,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                published_at=published_at,
                updated_at=updated_at,
                url=abs_url,
                pdf_url=pdf_url,
                metadata=metadata,
            )
        )

    return papers


def _slugify(value: str, max_length: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (slug or "query")[:max_length]


def load_papers_from_cache(cache_dir: Path) -> list[RawPaper]:
    """Re-parse cached raw Atom XML pages from a data/raw/ snapshot directory."""
    xml_files = sorted(cache_dir.glob("page_*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No page_*.xml files found in {cache_dir}")

    papers: list[RawPaper] = []
    for xml_file in xml_files:
        papers.extend(parse_arxiv_atom_xml(xml_file.read_text(encoding="utf-8")))
    return papers


class ArxivExtractor:
    """Rate-limited arXiv API client with retries and raw disk caching."""

    def __init__(
        self,
        *,
        base_url: str = "https://export.arxiv.org/api/query",
        raw_data_dir: Path = Path("data/raw"),
        rate_limit_seconds: float = 3.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        user_agent: str = "pgvector-app/0.1 (+https://github.com/local/pgvector-app)",
        client: httpx.Client | None = None,
        rate_limiter: RateLimiter | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url
        self.raw_data_dir = Path(raw_data_dir)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.user_agent = user_agent
        self._external_client = client
        self._sleeper = sleeper
        self.rate_limiter = rate_limiter or RateLimiter(
            min_interval_seconds=rate_limit_seconds,
            sleeper=sleeper,
        )

    def _request_page(
        self,
        client: httpx.Client,
        *,
        search_query: str,
        start: int,
        max_results: int,
        sort_by: str,
        sort_order: str,
    ) -> str:
        params = {
            "search_query": search_query,
            "start": str(start),
            "max_results": str(max_results),
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait()
            try:
                response = client.get(self.base_url, params=params)
                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else min(30.0, 2.0**attempt)
                    )
                    self._sleeper(delay)
                    continue
                response.raise_for_status()
                return response.text
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                self._sleeper(min(30.0, 2.0**attempt))

        raise RuntimeError(f"Failed to fetch arXiv page: {last_error}")

    def fetch(
        self,
        search_query: str = "cat:cs.*",
        *,
        max_results: int = 25,
        start: int = 0,
        page_size: int = 50,
        sort_by: str = "submittedDate",
        sort_order: str = "descending",
        save_cache: bool = True,
    ) -> ExtractResult:
        """Fetch papers matching search_query and optionally persist raw XML + JSONL cache."""
        if max_results <= 0:
            raise ValueError("max_results must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")

        cache_dir: Path | None = None
        if save_cache:
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            cache_dir = self.raw_data_dir / f"{timestamp}_{_slugify(search_query)}"
            cache_dir.mkdir(parents=True, exist_ok=True)

        papers: list[RawPaper] = []
        pages_fetched = 0
        offset = start

        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
        )

        try:
            while len(papers) < max_results:
                batch_limit = min(page_size, max_results - len(papers))
                xml_text = self._request_page(
                    client,
                    search_query=search_query,
                    start=offset,
                    max_results=batch_limit,
                    sort_by=sort_by,
                    sort_order=sort_order,
                )
                if cache_dir is not None:
                    page_path = cache_dir / f"page_{pages_fetched:03d}.xml"
                    page_path.write_text(xml_text, encoding="utf-8")

                page_papers = parse_arxiv_atom_xml(xml_text)
                pages_fetched += 1
                if not page_papers:
                    break

                papers.extend(page_papers)
                offset += len(page_papers)
                if len(page_papers) < batch_limit:
                    break
        finally:
            if owns_client:
                client.close()

        papers = papers[:max_results]

        if cache_dir is not None:
            jsonl_path = cache_dir / "papers.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for paper in papers:
                    fh.write(json.dumps(paper.to_dict(), ensure_ascii=False) + "\n")

            manifest = {
                "fetched_at": datetime.now(UTC).isoformat(),
                "source": "arxiv",
                "search_query": search_query,
                "start": start,
                "max_results": max_results,
                "pages_fetched": pages_fetched,
                "paper_count": len(papers),
            }
            (cache_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )

        return ExtractResult(
            query=search_query,
            papers=papers,
            cache_dir=cache_dir,
            pages_fetched=pages_fetched,
        )
