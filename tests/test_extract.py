"""Unit tests for the arXiv Extract stage."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from app.extract import (
    ArxivExtractor,
    RateLimiter,
    load_papers_from_cache,
    parse_arxiv_atom_xml,
    parse_arxiv_id,
)

SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <updated>2024-01-20T12:00:00Z</updated>
    <published>2024-01-15T08:30:00Z</published>
    <title>Hybrid Retrieval
      with pgvector</title>
    <summary>  We study dense-sparse retrieval over CS papers.  </summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
    <link href="http://arxiv.org/abs/2401.12345v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v2"
          rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.IR"/>
    <category term="cs.IR"/>
    <category term="cs.DB"/>
  </entry>
</feed>
"""


def test_parse_arxiv_id_splits_version() -> None:
    assert parse_arxiv_id("http://arxiv.org/abs/2401.12345v2") == ("2401.12345", "v2")
    assert parse_arxiv_id("2401.12345") == ("2401.12345", None)


def test_parse_arxiv_atom_xml_extracts_fields() -> None:
    papers = parse_arxiv_atom_xml(SAMPLE_ATOM_XML)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.source == "arxiv"
    assert paper.source_id == "2401.12345"
    assert paper.source_version == "v2"
    assert paper.authors == ["Ada Lovelace", "Alan Turing"]
    assert paper.categories == ["cs.IR", "cs.DB"]
    assert paper.pdf_url == "http://arxiv.org/pdf/2401.12345v2"
    assert paper.metadata["primary_category"] == "cs.IR"
    assert paper.metadata["arxiv_version"] == "v2"


def test_rate_limiter_enforces_min_interval() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(min_interval_seconds=3.0, clock=fake_clock, sleeper=fake_sleep)
    assert limiter.wait() == 0.0
    now[0] += 1.0
    slept = limiter.wait()
    assert slept == 2.0
    assert sleeps == [2.0]


def test_arxiv_extractor_retries_and_caches_raw_files(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, text=SAMPLE_ATOM_XML)

    sleeps: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    extractor = ArxivExtractor(
        raw_data_dir=tmp_path / "raw",
        rate_limit_seconds=0.0,
        client=client,
        sleeper=sleeps.append,
    )

    result = extractor.fetch("cat:cs.IR", max_results=5, page_size=5, save_cache=True)
    client.close()

    assert calls == 2
    assert len(result.papers) == 1
    assert result.cache_dir is not None
    assert (result.cache_dir / "page_000.xml").exists()
    assert (result.cache_dir / "papers.jsonl").exists()
    manifest = json.loads((result.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["paper_count"] == 1

    reloaded = load_papers_from_cache(result.cache_dir)
    assert [p.source_id for p in reloaded] == ["2401.12345"]
