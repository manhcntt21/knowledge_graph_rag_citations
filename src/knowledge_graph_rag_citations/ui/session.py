"""
Streamlit session state bootstrap.

Call `init_session_state()` once at the top of `main()` to ensure all
required keys exist before any tab renders.

On first load it also checks Neo4j for existing data so the user does
not need to re-upload a PDF after a server restart.
"""

import logging

import streamlit as st

from knowledge_graph_rag_citations.cache import SlideCache
from knowledge_graph_rag_citations.graph import KnowledgeGraphManager
from knowledge_graph_rag_citations.pdf.processor import SlideContent

logger = logging.getLogger(__name__)

_slide_cache_store = SlideCache()


def _restore_from_neo4j(neo4j_uri: str, neo4j_user: str, neo4j_password: str) -> None:
    """
    Populate session state from existing Neo4j data + disk cache.
    Silently ignores connection errors (Neo4j may not be ready yet).
    """
    try:
        graph = KnowledgeGraphManager(neo4j_uri, neo4j_user, neo4j_password)
        docs  = graph.list_source_documents()
        graph.close()
    except Exception:
        return  # Neo4j not reachable — keep defaults

    if not docs:
        return

    st.session_state.graph_ready    = True
    st.session_state.processed_docs = docs

    # Restore thumbnails from disk cache
    cached = _slide_cache_store.load_all(docs)
    st.session_state.slide_cache.update(cached)

    # Rebuild minimal SlideContent objects for the preview grid
    restored: list[SlideContent] = []
    for source_id, img_b64 in st.session_state.slide_cache.items():
        try:
            filestem, slide_part = source_id.split("::")
            slide_num = int(slide_part.replace("slide_", ""))
        except (ValueError, AttributeError):
            continue

        restored.append(
            SlideContent(
                slide_number=slide_num,
                pdf_filename=filestem + ".pdf",
                raw_text="",
                vision_description="",
                image_descriptions=[],
                has_images=True,
                image_base64=img_b64,
            )
        )

    restored.sort(key=lambda s: s.slide_number)
    st.session_state.processed_slides = restored


def init_session_state(neo4j_uri: str, neo4j_user: str, neo4j_password: str) -> None:
    """
    Initialise all session-state keys on first run, then attempt to
    restore existing data from Neo4j + disk so the user sees prior work.

    Must be called before any tab is rendered.
    """
    if "graph_ready" in st.session_state:
        return  # Already initialised in this session

    st.session_state.graph_ready      = False
    st.session_state.processed_docs   = []
    st.session_state.slide_cache      = {}   # source_id → base64 PNG
    st.session_state.processed_slides = []   # SlideContent list for preview

    _restore_from_neo4j(neo4j_uri, neo4j_user, neo4j_password)
