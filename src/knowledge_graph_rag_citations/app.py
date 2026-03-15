"""
app.py – Streamlit entry point.

Run with:
    streamlit run app.py

This file is intentionally thin. All logic lives inside the `kg_rag` package.
"""

import os

import streamlit as st

from knowledge_graph_rag_citations.ui import (
    init_session_state,
    render_sidebar,
    render_upload_tab,
    render_qa_tab,
    render_stats_tab,
)


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def main() -> None:
    st.set_page_config(
        page_title="KG RAG – PowerPoint/PDF",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Knowledge Graph RAG – PowerPoint/PDF with Images")
    st.markdown(
        """
        Upload a **PDF exported from PowerPoint** (including slides with images, charts, diagrams).
        This system uses a **Vision LLM** to understand visual content and builds a **Knowledge Graph**
        for multi-hop Q&A with **verifiable slide-level citations**.
        """
    )

    # ── Sidebar (returns settings dict) ─────────────────────────────
    cfg = render_sidebar()

    # ── Session state (runs once per browser session) ────────────────
    init_session_state(cfg["neo4j_uri"], cfg["neo4j_user"], cfg["neo4j_password"])

    # ── Tabs ─────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📤 Upload & Process PDF",
        "❓ Q&A with Citations",
        "🔬 Graph Stats",
    ])

    with tab1:
        render_upload_tab(cfg, ollama_host=OLLAMA_HOST)

    with tab2:
        render_qa_tab(cfg)

    with tab3:
        render_stats_tab(cfg)


if __name__ == "__main__":
    main()
