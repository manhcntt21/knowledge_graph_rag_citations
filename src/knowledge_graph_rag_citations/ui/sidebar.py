"""
Streamlit sidebar – configuration panel.

Renders all user-adjustable settings and returns them as a plain dict
so the rest of the UI stays decoupled from Streamlit widget internals.
"""

import os
from typing import Any, Dict

import streamlit as st

from knowledge_graph_rag_citations.pdf import VISION_BACKENDS


def render_sidebar() -> Dict[str, Any]:
    """
    Draw the configuration sidebar and return a settings dict.

    Returns a dict with keys:
        neo4j_uri, neo4j_user, neo4j_password,
        text_model, vision_backend, vision_model, api_key, render_dpi
    """
    st.sidebar.header("⚙️ Configuration")

    # Neo4j connection
    st.sidebar.subheader("Neo4j")
    neo4j_uri      = st.sidebar.text_input("URI",      os.environ.get("NEO4J_URI",      "bolt://localhost:7687"))
    neo4j_user     = st.sidebar.text_input("User",     os.environ.get("NEO4J_USER",     "neo4j"))
    neo4j_password = st.sidebar.text_input("Password", os.environ.get("NEO4J_PASSWORD", "password"), type="password")

    # Text LLM
    st.sidebar.subheader("LLM (Text – Entity Extraction)")
    text_model = st.sidebar.selectbox(
        "Ollama Text Model",
        ["llama3.2:3b", "mistral", "phi3", "llama3.1"],
    )

    # Vision LLM
    st.sidebar.subheader("Vision LLM (Image/Chart Understanding)")
    vision_backend = st.sidebar.selectbox(
        "Vision Backend",
        options=list(VISION_BACKENDS.keys()),
        format_func=lambda k: VISION_BACKENDS[k],
    )

    vision_model = "llava:7b" # Default for Ollama
    api_key      = None

    if vision_backend == "ollama_llava":
        vision_model = st.sidebar.text_input("Ollama Vision Model", "llava:7b")
    elif vision_backend in ("claude", "openai"):
        provider = "Anthropic" if vision_backend == "claude" else "OpenAI"
        api_key = st.sidebar.text_input(f"{provider} API Key", type="password")

    # Render quality
    render_dpi = st.sidebar.slider("Render DPI (quality)", 72, 300, 150, step=24)

    return {
        "neo4j_uri":      neo4j_uri,
        "neo4j_user":     neo4j_user,
        "neo4j_password": neo4j_password,
        "text_model":     text_model,
        "vision_backend": vision_backend,
        "vision_model":   vision_model,
        "api_key":        api_key,
        "render_dpi":     render_dpi,
    }
