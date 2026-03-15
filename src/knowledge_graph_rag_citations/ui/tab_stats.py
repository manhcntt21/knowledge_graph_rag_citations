"""
Streamlit Tab 3 – Knowledge Graph Statistics.

Displays node/edge counts and provides a button to clear the graph.
"""

from typing import Any, Dict

import streamlit as st

from knowledge_graph_rag_citations.graph import KnowledgeGraphManager


def render_stats_tab(cfg: Dict[str, Any]) -> None:
    """Render the Graph Statistics tab."""
    st.header("🔬 Knowledge Graph Statistics")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📊 Show Stats"):
            _show_stats(cfg)

    with col2:
        if st.button("🗑️ Clear Graph"):
            _clear_graph(cfg)


def _show_stats(cfg: Dict[str, Any]) -> None:
    try:
        graph = KnowledgeGraphManager(
            cfg["neo4j_uri"], cfg["neo4j_user"], cfg["neo4j_password"]
        )
        stats = graph.get_stats()
        graph.close()

        st.metric("Entities",         stats["entities"])
        st.metric("Relationships",    stats["relationships"])
        st.metric("Slides indexed",   stats["slides_indexed"])
    except Exception as exc:
        st.error(f"Neo4j error: {exc}")


def _clear_graph(cfg: Dict[str, Any]) -> None:
    try:
        graph = KnowledgeGraphManager(
            cfg["neo4j_uri"], cfg["neo4j_user"], cfg["neo4j_password"]
        )
        graph.clear_graph()
        graph.close()

        st.session_state.graph_ready     = False
        st.session_state.processed_docs  = []
        st.session_state.slide_cache     = {}
        st.session_state.processed_slides = []

        # Xóa toàn bộ file JSON trong disk cache
        import pathlib
        for json_file in pathlib.Path(".slide_cache").glob("*.json"):
            json_file.unlink(missing_ok=True)

        st.success("Graph cleared!")
    except Exception as exc:
        st.error(f"Error clearing graph: {exc}")
