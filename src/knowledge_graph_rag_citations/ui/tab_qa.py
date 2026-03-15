"""
Streamlit Tab 2 – Q&A with Slide Citations.

Renders the query input, triggers multi-hop RAG, and displays:
  - Reasoning trace (collapsible)
  - Answer text
  - Citation cards with slide thumbnails
"""

import base64
from typing import Any, Dict

import streamlit as st

from knowledge_graph_rag_citations.graph import KnowledgeGraphManager
from knowledge_graph_rag_citations.llm import generate_answer_with_citations


def render_qa_tab(cfg: Dict[str, Any]) -> None:
    """Render the Q&A tab."""
    st.header("Step 2: Ask Questions")

    if not st.session_state.graph_ready:
        st.warning("⚠️ Please upload and process a PDF first.")
    else:
        st.info(f"📚 Loaded: {', '.join(st.session_state.processed_docs)}")

    query = st.text_input(
        "Your question:",
        "What are the main topics covered in this presentation?",
    )

    if st.button("🔍 Ask with Slide Citations") and st.session_state.graph_ready:
        _run_query(query, cfg)


def _run_query(query: str, cfg: Dict[str, Any]) -> None:
    with st.spinner("Traversing knowledge graph..."):
        try:
            graph = KnowledgeGraphManager(
                cfg["neo4j_uri"], cfg["neo4j_user"], cfg["neo4j_password"]
            )
            result = generate_answer_with_citations(
                query,
                graph,
                model=cfg["text_model"],
                slide_cache=st.session_state.slide_cache,
            )
            graph.close()
        except Exception as exc:
            st.error(f"Error generating answer: {exc}")
            return

    # ── Reasoning trace ──────────────────────────────────────────────
    with st.expander("🧠 Reasoning Trace"):
        for step in result.reasoning_trace:
            st.write(step)

    # ── Answer ───────────────────────────────────────────────────────
    st.subheader("💬 Answer")
    st.markdown(result.answer)

    # ── Citations with thumbnails ────────────────────────────────────
    st.subheader("📌 Source Citations")
    if result.citations:
        for i, cit in enumerate(result.citations):
            with st.expander(f"Citation [{i + 1}] — {cit.source_document}"):
                col_img, col_info = st.columns([1, 2])

                with col_img:
                    if cit.slide_image_b64:
                        st.image(
                            base64.b64decode(cit.slide_image_b64),
                            caption=f"Slide {cit.slide_number}",
                            width="stretch",
                        )
                    else:
                        st.info("No thumbnail available")

                with col_info:
                    st.markdown(f"**Source:** `{cit.source_document}`")
                    st.markdown(f"**Slide:** {cit.slide_number}")
                    st.markdown(f"**Confidence:** {cit.confidence:.0%}")
                    st.markdown(f"**Context:** {cit.source_text[:300]}...")
                    st.markdown(f"**Path:** {' → '.join(cit.reasoning_path)}")
    else:
        st.info("No citations extracted. Try a more specific question.")
