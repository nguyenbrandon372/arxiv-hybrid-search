"""Streamlit side-by-side comparison UI for FTS, pgvector, and RRF hybrid search."""

from __future__ import annotations

import streamlit as st

from app.config import Settings
from app.embed import SentenceTransformerEmbedder
from app.load import format_pgvector
from app.search import HybridSearcher

st.set_page_config(page_title="arXiv Hybrid Search", layout="wide")


@st.cache_resource
def get_resources() -> tuple[Settings, SentenceTransformerEmbedder]:
    """Load settings and SentenceTransformer embedder once per Streamlit process."""
    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    return settings, embedder


def main() -> None:
    st.title("arXiv CS Hybrid Search")
    settings, embedder = get_resources()

    with st.sidebar:
        st.header("Search Parameters")
        k = st.slider("k", 5, 50, 10)
        ef = st.select_slider("ef_search", [16, 32, 64, 128, 200, 256], value=64)
        rrf_k = int(st.number_input("RRF k", min_value=1, max_value=100, value=20))
        w_vec = float(
            st.number_input("vector weight", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
        )
        w_fts = float(
            st.number_input("FTS weight", min_value=0.0, max_value=5.0, value=1.5, step=0.5)
        )

    query = st.text_input("Query", placeholder="Enter a keyword, acronym, or research question...")
    if not query.strip():
        return

    vec = embedder.embed_texts([query.strip()], batch_size=1)[0]
    qvec_literal = format_pgvector(vec, expected_dim=embedder.dimension)
    searcher = HybridSearcher.from_settings(settings, embedder=embedder, ef_search=int(ef))

    cols = st.columns(3)
    runs = {
        "FTS": lambda: searcher.search(query, mode="fts", top_k=k, dedupe_docs=True),
        "Vector": lambda: searcher.search(
            query,
            mode="vector",
            top_k=k,
            dedupe_docs=True,
            query_vector_literal=qvec_literal,
        ),
        "Hybrid": lambda: searcher.search(
            query,
            mode="hybrid",
            top_k=k,
            rrf_k=rrf_k,
            vec_weight=w_vec,
            fts_weight=w_fts,
            dedupe_docs=True,
            query_vector_literal=qvec_literal,
        ),
    }

    for col, (name, run) in zip(cols, runs.items(), strict=True):
        resp = run()
        with col:
            st.subheader(name)
            for idx, hit in enumerate(resp.results, start=1):
                url = hit.url or f"https://arxiv.org/abs/{hit.source_id}"
                st.markdown(
                    f"**{idx}. [{hit.title}]({url})**  \n"
                    f"<small>`{hit.source_id}` · score `{hit.score:.4f}`</small>",
                    unsafe_allow_html=True,
                )
                preview = hit.content[:300].rstrip()
                st.caption(f"{preview}..." if len(hit.content) > 300 else preview)


if __name__ == "__main__":
    main()
