"""Streamlit side-by-side comparison UI for FTS, pgvector, and RRF hybrid search."""

from __future__ import annotations

import html
import time
from collections import defaultdict
from pathlib import Path

import streamlit as st

from app.config import Settings
from app.embed import SentenceTransformerEmbedder
from app.eval_metrics import EvalQuery, load_eval_queries, ndcg_at_k
from app.llm import OllamaLLM
from app.load import format_pgvector
from app.rag import DebertaNLI, generate_grounded_answer
from app.search import HybridSearcher, SearchResult

st.set_page_config(page_title="arXiv Hybrid Search", layout="wide")

EVAL_QUERIES_PATH = Path("eval/queries.jsonl")

# Curated showcase examples (one per benchmark query type) highlighting FTS, Vector, and Hybrid.
PREFERRED_EXAMPLE_IDS: dict[str, str] = {
    "acronym": "q19",
    "lexical": "q01",
    "semantic": "q32",
    "hybrid": "q06",
    "multi_doc": "q36",
    "hard_nl": "q07",
    "hard_cross_domain": "q49",
    "hard_disambig": "q134",
    "hard_multi_doc": "q146",
}

_BADGE_STYLES: dict[str, str] = {
    "All 3": "background:#dcfce7;color:#166534;border:1px solid #86efac;",
    "FTS + Hybrid": "background:#fef3c7;color:#92400e;border:1px solid #fcd34d;",
    "Vec + Hybrid": "background:#dbeafe;color:#1e40af;border:1px solid #93c5fd;",
    "FTS + Vec": "background:#f3e8ff;color:#6b21a8;border:1px solid #d8b4fe;",
}

_STATUS_STYLES: dict[str, tuple[str, str]] = {
    "supported": ("background:#dcfce7;color:#14532d;border-left:4px solid #22c55e;", "Supported"),
    "unsupported": (
        "background:#fee2e2;color:#7f1d1d;border-left:4px solid #ef4444;",
        "Unsupported",
    ),
    "uncited": ("background:#fef3c7;color:#78350f;border-left:4px solid #f59e0b;", "Uncited"),
    "invalid": ("background:#f3e8ff;color:#581c87;border-left:4px solid #a855f7;", "Invalid ID"),
}


@st.cache_resource
def get_nli_checker(model_name: str) -> DebertaNLI:
    """Cache the DeBERTa NLI cross-encoder lazily when the Answer tab is used."""
    return DebertaNLI(model_name=model_name)


@st.cache_resource
def get_resources() -> tuple[Settings, SentenceTransformerEmbedder]:
    """Load settings and SentenceTransformer embedder once per Streamlit process."""
    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    # Warm up the model once so first-query embed latency reflects inference, not weight load.
    embedder.embed_texts(["warmup"], batch_size=1)
    return settings, embedder


@st.cache_data
def load_eval_index() -> tuple[dict[str, EvalQuery], list[tuple[str, str]]]:
    """Load eval queries for eval-mode grading and build a one-per-type example list."""
    if not EVAL_QUERIES_PATH.exists():
        return {}, []

    queries = load_eval_queries(EVAL_QUERIES_PATH)
    by_text = {q.query.strip().lower(): q for q in queries}
    by_id = {q.query_id: q for q in queries}

    examples: list[tuple[str, str]] = []
    seen_types: set[str] = set()
    for qtype, qid in PREFERRED_EXAMPLE_IDS.items():
        if qid in by_id:
            q = by_id[qid]
            short = q.query if len(q.query) <= 68 else q.query[:65].rstrip() + "..."
            examples.append((f"[{qtype}] {short}", q.query))
            seen_types.add(qtype)

    for q in queries:
        qtype = q.category or "other"
        if qtype not in seen_types:
            short = q.query if len(q.query) <= 68 else q.query[:65].rstrip() + "..."
            examples.append((f"[{qtype}] {short}", q.query))
            seen_types.add(qtype)

    return by_text, examples


def format_highlighted_snippet(snippet: str, *, max_chars: int = 210) -> str:
    """Safely convert PostgreSQL ts_headline <<...>> delimiters into HTML <mark> tags."""
    trimmed = snippet.strip()
    if len(trimmed) > max_chars:
        trimmed = trimmed[: max_chars - 3].rstrip() + "..."
    escaped = html.escape(trimmed)
    return escaped.replace(
        "&lt;&lt;",
        '<mark style="background:#fef08a;color:#111827;padding:0 3px;border-radius:3px;">',
    ).replace("&gt;&gt;", "</mark>")


def _overlap_label(cols_present: list[str]) -> str | None:
    if len(cols_present) < 2:
        return None
    if len(cols_present) == 3:
        return "All 3"
    return " + ".join(cols_present)


def _render_badge(label: str, style: str) -> str:
    return (
        f'<span style="display:inline-block;font-size:0.74rem;font-weight:600;'
        f'padding:1px 7px;border-radius:999px;margin-right:4px;{style}">'
        f"{html.escape(label)}</span>"
    )


def _render_result_card(
    rank: int,
    hit: SearchResult,
    *,
    col_name: str,
    overlap_cols: list[str],
    rel_grade: int | None,
) -> None:
    url = hit.url or f"https://arxiv.org/abs/{hit.source_id}"
    rel_prefix = "✅ " if rel_grade is not None else ""

    badges: list[str] = []
    if rel_grade is not None:
        badges.append(
            _render_badge(
                f"Relevant (grade {rel_grade})",
                "background:#dcfce7;color:#14532d;border:1px solid #4ade80;",
            )
        )
    ov_label = _overlap_label(overlap_cols)
    if ov_label is not None:
        badges.append(
            _render_badge(
                f"Overlap: {ov_label}",
                _BADGE_STYLES.get(ov_label, "background:#f3f4f6;color:#374151;"),
            )
        )

    rank_expl = ""
    if col_name == "Hybrid":
        fts_part = f"fts #{hit.fts_rank}" if hit.fts_rank is not None else "fts —"
        vec_part = f"vec #{hit.vec_rank}" if hit.vec_rank is not None else "vec —"
        rank_expl = f" · <b>{fts_part} · {vec_part}</b>"

    badge_html = f"<div style='margin:2px 0 4px 0;'>{''.join(badges)}</div>" if badges else ""
    st.markdown(
        f"**{rank}. {rel_prefix}[{hit.title}]({url})**  \n"
        f"<small><code>{html.escape(hit.source_id)}</code> · "
        f"score <code>{hit.score:.4f}</code>{rank_expl}</small>"
        f"{badge_html}",
        unsafe_allow_html=True,
    )

    if "<<" in hit.snippet and ">>" in hit.snippet:
        st.markdown(
            f"<div style='font-size:0.86rem;opacity:0.88;line-height:1.45;"
            f"margin-bottom:0.65rem;'>{format_highlighted_snippet(hit.snippet)}</div>",
            unsafe_allow_html=True,
        )
    else:
        preview = " ".join(hit.content.split())
        preview = preview[:190].rstrip() + "..." if len(preview) > 190 else preview
        st.caption(preview)


def _inject_compact_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }
        h1 { font-size: 1.65rem !important; margin-bottom: 0.2rem !important; }
        h3 { font-size: 1.2rem !important; padding-top: 0.1rem !important; }
        [data-testid="stMetricLabel"] p { font-size: 0.78rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.3rem !important; line-height: 1.2 !important; }
        hr { margin: 0.45rem 0 0.65rem 0 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_answer_tab(
    *,
    settings: Settings,
    embedder: SentenceTransformerEmbedder,
    ef: int,
    rrf_k: int,
    w_vec: float,
    w_fts: float,
) -> None:
    st.caption(
        f"Grounded QA via Ollama (`{settings.ollama_model}`, `num_ctx={settings.ollama_num_ctx}`) "
        f"+ NLI citation check (`{settings.nli_model}`, `thr={settings.nli_threshold}`)"
    )
    c1, c2 = st.columns([3, 1])
    with c1:
        rag_query = st.text_input(
            "Question",
            key="rag_query_input",
            placeholder="Ask a research question grounded in ingested arXiv papers...",
        )
    with c2:
        rag_k = st.slider("Context chunks (k)", 1, 12, 6, key="rag_k_slider")

    strict_mode = st.checkbox(
        "Strict mode (drop unsupported sentences; abstain if none remain)",
        value=False,
        key="rag_strict_checkbox",
    )
    if not st.button("Generate Verified Answer", type="primary", key="rag_run_button"):
        return

    cleaned_rag = rag_query.strip()
    if not cleaned_rag:
        st.warning("Enter a question first.")
        return

    import httpx

    searcher = HybridSearcher.from_settings(settings, embedder=embedder, ef_search=int(ef))
    llm = OllamaLLM(
        model=settings.ollama_model,
        host=settings.ollama_host,
        num_ctx=settings.ollama_num_ctx,
    )
    nli = get_nli_checker(settings.nli_model)

    with st.spinner("Retrieving sources, generating answer, and verifying citations..."):
        try:
            resp = generate_grounded_answer(
                cleaned_rag,
                searcher=searcher,
                llm=llm,
                nli=nli,
                k=int(rag_k),
                strict=strict_mode,
                nli_threshold=settings.nli_threshold,
                rrf_k=rrf_k,
                vec_weight=w_vec,
                fts_weight=w_fts,
            )
        except httpx.HTTPError as exc:
            st.error(
                f"Could not reach Ollama at `{settings.ollama_host}` ({type(exc).__name__}). "
                f"Start Ollama and pull `{settings.ollama_model}` first."
            )
            return

    t1, t2, t3 = st.columns(3)
    t1.metric("Retrieve", f"{resp.timings.retrieve_ms:.1f} ms")
    t2.metric("Generate", f"{resp.timings.gen_ms:.0f} ms")
    t3.metric("NLI Check", f"{resp.timings.check_ms:.1f} ms")
    st.divider()

    if resp.abstained:
        st.warning("Abstained: the retrieved sources do not support an answer to this question.")
    else:
        for sent in resp.sentences:
            style, label = _STATUS_STYLES[sent.status]
            cite_str = ", ".join(sent.citations) if sent.citations else "none"
            prob_str = f" · p={sent.entail_p:.2f}" if sent.entail_p is not None else ""
            st.markdown(
                f"<div style='padding:8px 12px;border-radius:6px;margin-bottom:8px;{style}'>"
                f"{html.escape(sent.text)} "
                f"<span style='font-size:0.78rem;font-weight:600;margin-left:6px;'>"
                f"[{html.escape(cite_str)}] · {label}{prob_str}</span></div>",
                unsafe_allow_html=True,
            )

    if resp.sources:
        with st.expander(f"Retrieved Sources ({len(resp.sources)})", expanded=True):
            for src in resp.sources:
                url = src.url or f"https://arxiv.org/abs/{src.arxiv_id}"
                st.markdown(f"**[{src.id}] [{src.title}]({url})** (`arXiv:{src.arxiv_id}`)")
                st.caption(src.content[:300] + ("..." if len(src.content) > 300 else ""))


def main() -> None:
    _inject_compact_styles()
    st.title("arXiv CS Hybrid Search — FTS vs. pgvector vs. RRF")
    settings, embedder = get_resources()
    eval_by_text, example_options = load_eval_index()

    with st.sidebar:
        st.header("Retrieval Controls")
        k = st.slider("k", 5, 50, 10)
        ef = st.select_slider("ef_search", [16, 32, 64, 128, 200, 256], value=64)
        rrf_k = int(st.number_input("RRF k", min_value=1, max_value=100, value=20))
        w_vec = float(
            st.number_input("vector weight", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
        )
        w_fts = float(
            st.number_input("FTS weight", min_value=0.0, max_value=5.0, value=1.5, step=0.5)
        )

    tab_search, tab_answer = st.tabs(["Search Comparison", "Answer (RAG)"])

    with tab_search:
        if example_options:
            label_to_query = dict(example_options)
            option_labels = ["(Type custom query)", *label_to_query.keys()]

            def _on_example_change() -> None:
                picked = st.session_state.get("example_selector")
                if picked in label_to_query:
                    st.session_state["query_input"] = label_to_query[picked]

            st.selectbox(
                "Example benchmark query (one per type)",
                options=option_labels,
                key="example_selector",
                on_change=_on_example_change,
            )

        query = st.text_input(
            "Query",
            key="query_input",
            placeholder="Enter a keyword, acronym, or research question...",
        )
        cleaned = query.strip()
        if not cleaned:
            st.info("Enter a query above or pick an example from the dropdown to compare modes.")
        else:
            t_emb = time.perf_counter()
            vec = embedder.embed_texts([cleaned], batch_size=1)[0]
            embed_ms = (time.perf_counter() - t_emb) * 1000.0
            qvec_literal = format_pgvector(vec, expected_dim=embedder.dimension)

            searcher = HybridSearcher.from_settings(settings, embedder=embedder, ef_search=int(ef))
            eval_match = eval_by_text.get(cleaned.lower())

            mode_specs = [
                (
                    "FTS",
                    lambda: searcher.search(cleaned, mode="fts", top_k=k, dedupe_docs=True),
                ),
                (
                    "Vector",
                    lambda: searcher.search(
                        cleaned,
                        mode="vector",
                        top_k=k,
                        dedupe_docs=True,
                        query_vector_literal=qvec_literal,
                    ),
                ),
                (
                    "Hybrid",
                    lambda: searcher.search(
                        cleaned,
                        mode="hybrid",
                        top_k=k,
                        rrf_k=rrf_k,
                        vec_weight=w_vec,
                        fts_weight=w_fts,
                        dedupe_docs=True,
                        query_vector_literal=qvec_literal,
                    ),
                ),
            ]

            results_by_col: dict[str, list[SearchResult]] = {}
            timings_ms: dict[str, float] = {}
            doc_membership: dict[str, list[str]] = defaultdict(list)

            for col_name, runner in mode_specs:
                t0 = time.perf_counter()
                resp = runner()
                timings_ms[col_name] = (time.perf_counter() - t0) * 1000.0
                results_by_col[col_name] = resp.results
                short_name = "Vec" if col_name == "Vector" else col_name
                for hit in resp.results:
                    if short_name not in doc_membership[hit.source_id]:
                        doc_membership[hit.source_id].append(short_name)

            meta_bits = [
                f"Embedded once in **{embed_ms:.1f} ms** "
                f"(`k={k}`, `ef_search={ef}`, `RRF k={rrf_k}`, "
                f"`w_vec={w_vec:g}`, `w_fts={w_fts:g}`)"
            ]
            if eval_match is not None:
                meta_bits.append(
                    f"**Eval Mode Active:** `{eval_match.query_id}` (`{eval_match.category}`) · "
                    f"{len(eval_match.relevant)} relevant paper(s)"
                )
            st.caption(" · ".join(meta_bits))

            cols = st.columns(3)
            for col, (col_name, _) in zip(cols, mode_specs, strict=True):
                hits = results_by_col[col_name]
                with col:
                    st.subheader(col_name)
                    if eval_match is not None:
                        ndcg5 = ndcg_at_k([h.source_id for h in hits], eval_match.relevant, k=5)
                        m1, m2 = st.columns(2)
                        m1.metric("DB Latency", f"{timings_ms[col_name]:.1f} ms")
                        m2.metric("nDCG@5", f"{ndcg5:.4f}")
                    else:
                        st.metric("DB Latency", f"{timings_ms[col_name]:.1f} ms")

                    st.divider()
                    if not hits:
                        st.caption("No results.")
                        continue

                    for idx, hit in enumerate(hits, start=1):
                        rel_grade = (
                            eval_match.relevant.get(hit.source_id)
                            if eval_match is not None
                            else None
                        )
                        _render_result_card(
                            idx,
                            hit,
                            col_name=col_name,
                            overlap_cols=doc_membership[hit.source_id],
                            rel_grade=rel_grade,
                        )

    with tab_answer:
        _render_answer_tab(
            settings=settings,
            embedder=embedder,
            ef=int(ef),
            rrf_k=rrf_k,
            w_vec=w_vec,
            w_fts=w_fts,
        )


if __name__ == "__main__":
    main()
