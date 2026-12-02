"""Smoke test for the Streamlit side-by-side comparison UI."""

from __future__ import annotations

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_runs_example_query() -> None:
    at = st_testing.AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    at.text_input[0].input("HNSW index recall").run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["FTS", "Vector", "Hybrid"]
    assert len(at.metric) == 3


def test_app_eval_mode_shows_ndcg_metrics() -> None:
    at = st_testing.AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    at.text_input[0].input("NoeVera").run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["FTS", "Vector", "Hybrid"]
    # Eval mode renders 2 metrics per column (DB Latency + nDCG@5).
    assert len(at.metric) == 6
