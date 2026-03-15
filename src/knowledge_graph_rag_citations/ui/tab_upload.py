"""
Streamlit Tab 1 – Upload & Process PDF.

Handles:
  - File upload and caching to disk.
  - Selecting a previously processed PDF.
  - Triggering the PDF → Knowledge Graph pipeline.
  - Previewing rendered slide thumbnails.
"""

import base64
import os
from typing import Any, Dict

import streamlit as st

from knowledge_graph_rag_citations.cache import SlideCache
from knowledge_graph_rag_citations.graph import KnowledgeGraphManager
from knowledge_graph_rag_citations.llm import extract_entities_from_slide
from knowledge_graph_rag_citations.models import Entity, Relationship
from knowledge_graph_rag_citations.pdf import process_pdf_slides, ProcessedPDF
from knowledge_graph_rag_citations.llm.extractor import resolve_entities

_slide_cache_store = SlideCache()


def _get_cached_pdf_dir():
    """Return the path object for the local PDF cache directory."""
    import pathlib
    d = pathlib.Path(".slide_cache")
    d.mkdir(exist_ok=True)
    return d


def _save_and_register_pdf(uploaded_file) -> str:
    """Write an uploaded file to the cache dir and return its path."""
    cache_dir = _get_cached_pdf_dir()
    pdf_path = cache_dir / uploaded_file.name
    pdf_path.write_bytes(uploaded_file.read())
    return str(pdf_path)


def _build_progress_callback(progress_bar, status_text):
    def callback(current: int, total: int, message: str):
        progress_bar.progress(current / total)
        status_text.text(message)
    return callback


def _run_pdf_pipeline(
    pdf_path: str,
    pdf_name: str,
    cfg: Dict[str, Any],
    slide_range,
    ollama_host: str,
) -> None:
    """
    Core pipeline: render slides → extract entities → write to Neo4j.
    Updates st.session_state directly.
    """
    progress_bar = st.progress(0)
    status_text  = st.empty()
    on_progress  = _build_progress_callback(progress_bar, status_text)

    # ── Step A: Process PDF ──────────────────────────────────────────
    status_text.text("🖼️ Rendering and analyzing slides...")
    try:
        result: ProcessedPDF = process_pdf_slides(
            pdf_path=pdf_path,
            vision_backend=cfg["vision_backend"],
            vision_model=cfg["vision_model"],
            ollama_host=ollama_host,
            api_key=cfg.get("api_key"),
            dpi=cfg["render_dpi"],
            slide_range=slide_range,
            progress_callback=on_progress,
        )
    except ImportError as exc:
        st.error(f"Missing dependency: {exc}")
        return

    # ── Step B: Build Knowledge Graph ────────────────────────────────
    status_text.text("🕸️ Building knowledge graph...")
    try:
        graph = KnowledgeGraphManager(
            cfg["neo4j_uri"], cfg["neo4j_user"], cfg["neo4j_password"]
        )
        # total_entities = total_rels = 0

        # Lấy danh sách source_id đã có trong Neo4j
        already_indexed = set(graph.list_indexed_sources())

        # --- Loop 1: Extract tất cả slides, chưa write vào Neo4j ---
        all_entities: list[Entity] = []
        all_rels: list[Relationship] = []

        for i, slide in enumerate(result.slides):
            on_progress(
                i + 1, len(result.slides),
                f"Extracting entities from slide {slide.slide_number}..."
            )
            # Bỏ qua slide đã được index
            if slide.source_id in already_indexed:
                continue

            entities, rels = extract_entities_from_slide(slide, model=cfg["text_model"])
            #
            # for entity in entities:
            #     graph.add_entity(entity)
            # for rel in rels:
            #     graph.add_relationship(rel)


            # Thu thập lại, chưa write — cần resolve cross-slide trước
            all_entities.extend(entities)
            all_rels.extend(rels)

            # Cache thumbnail for later citation display
            if slide.image_base64:
                st.session_state.slide_cache[slide.source_id] = slide.image_base64

            # total_entities += len(entities)
            # total_rels     += len(rels)

        # --- Loop 2: Resolve entity trùng tên giữa các slide, rồi mới write ---
        status_text.text("🔗 Resolving entities across slides...")
        resolved_entities, resolved_rels = resolve_entities(all_entities, all_rels)

        for entity in resolved_entities:
            graph.add_entity(entity)
        for rel in resolved_rels:
            graph.add_relationship(rel)

        # Lấy tổng thực tế trong Neo4j sau khi write
        stats = graph.get_stats()

        total_entities = len(resolved_entities)
        total_rels     = len(resolved_rels)

        graph.close()

    except Exception as exc:
        st.error(f"Knowledge Graph error: {exc}")
        st.info("Make sure Neo4j is running.")
        return

    # ── Step C: Update session state ─────────────────────────────────
    progress_bar.progress(1.0)
    status_text.text("✅ Done!")

    st.success(
        f"✅ Processed **{len(result.slides)} slides** → "
        f"added **{total_entities} entities**, **{total_rels} relationships** | "
        f"Graph total: **{stats['entities']} entities**, **{stats['relationships']} relationships**"
    )

    if result.processing_errors:
        with st.expander(f"⚠️ {len(result.processing_errors)} processing errors"):
            for err in result.processing_errors:
                st.write(err)

    st.session_state.graph_ready = True
    if pdf_name not in st.session_state.processed_docs:
        st.session_state.processed_docs.append(pdf_name)

    # Merge new slides (avoid duplicates by source_id = filename + slide_number)
    existing_ids = {s.source_id for s in st.session_state.processed_slides}
    for slide in result.slides:
        if slide.source_id not in existing_ids:
            st.session_state.processed_slides.append(slide)
    st.session_state.processed_slides.sort(key=lambda s: (s.pdf_filename, s.slide_number))

    # Persist thumbnails to disk
    pdf_stem = os.path.splitext(pdf_name)[0]
    pdf_slide_cache = {
        k: v for k, v in st.session_state.slide_cache.items()
        if k.startswith(pdf_stem + "::")
    }
    _slide_cache_store.save(pdf_name, pdf_slide_cache)


def _render_slide_grid(slides: list) -> None:
    """Render a 3-column thumbnail grid for a list of SlideContent objects."""
    cols = st.columns(3)
    for idx, slide in enumerate(slides):
        with cols[idx % 3]:
            st.markdown(f"**Slide {slide.slide_number}** {'🖼️' if slide.has_images else '📝'}")
            if slide.image_base64:
                st.image(base64.b64decode(slide.image_base64), width="stretch")
            if slide.vision_description:
                st.caption(slide.vision_description[:150] + "...")


def render_upload_tab(cfg: Dict[str, Any], ollama_host: str) -> None:
    """Render the 'Upload & Process PDF' tab."""
    st.header("Step 1: Upload PowerPoint PDF")

    cache_dir = _get_cached_pdf_dir()

    # ── File upload ──────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload PDF (PowerPoint exported as PDF)",
        type=["pdf"],
        help="Export your .pptx as PDF: File → Export → PDF",
    )

    if uploaded_file is not None:
        saved_path = _save_and_register_pdf(uploaded_file)
        st.session_state.active_pdf      = saved_path
        st.session_state.active_pdf_name = uploaded_file.name

    # ── Or pick a previously cached PDF ─────────────────────────────
    cached_pdfs = sorted(cache_dir.glob("*.pdf"))
    if cached_pdfs and uploaded_file is None:
        selected = st.selectbox(
            "Or select a previously processed PDF:",
            options=[p.name for p in cached_pdfs],
        )
        st.session_state.active_pdf      = str(cache_dir / selected)
        st.session_state.active_pdf_name = selected

    # ── Slide range selector ─────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        process_all = st.checkbox("Process all slides", value=True)
    with col2:
        slide_from = slide_to = None
        if not process_all:
            slide_from = st.number_input("From slide", min_value=1, value=1)
            slide_to   = st.number_input("To slide",   min_value=1, value=10)

    slide_range = None if process_all else (int(slide_from), int(slide_to))

    # ── Process button ───────────────────────────────────────────────
    active_pdf      = st.session_state.get("active_pdf")
    active_pdf_name = st.session_state.get("active_pdf_name", "")

    if active_pdf and st.button("🚀 Process Slides & Build Knowledge Graph"):
        _run_pdf_pipeline(active_pdf, active_pdf_name, cfg, slide_range, ollama_host)

    # ── Slide preview grid (grouped by PDF file) ─────────────────────
    if st.session_state.processed_slides:
        with st.expander("🔍 Preview processed slides", expanded=False):
            # Group slides by pdf_filename, preserving insertion order
            slides_by_file: Dict[str, list] = {}
            for slide in st.session_state.processed_slides:
                slides_by_file.setdefault(slide.pdf_filename, []).append(slide)

            if len(slides_by_file) == 1:
                # Only one file — render directly without tabs
                filename, slides = next(iter(slides_by_file.items()))
                _render_slide_grid(slides)
            else:
                # Multiple files — one tab per PDF
                tab_labels = [f"📄 {fname}" for fname in slides_by_file]
                tabs = st.tabs(tab_labels)
                for tab, (filename, slides) in zip(tabs, slides_by_file.items()):
                    with tab:
                        st.caption(f"{len(slides)} slide(s)")
                        _render_slide_grid(slides)
