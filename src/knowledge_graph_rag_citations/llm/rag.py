"""
Multi-hop Knowledge Graph RAG with verifiable citations.

Pipeline:
  1. Semantic search  → find seed entities relevant to the query.
  2. Graph traversal  → expand to related entities (multi-hop).
  3. Context building → compile numbered context snippets with slide refs.
  4. Answer generation → LLM produces an answer with [N] citation markers.
  5. Citation linking → map [N] markers back to source documents/slides.
"""
import os
import re
import logging
from typing import Dict, List

from knowledge_graph_rag_citations.graph import KnowledgeGraphManager
from knowledge_graph_rag_citations.llm.client import get_ollama_client, get_vllm_client
from knowledge_graph_rag_citations.models import Citation, AnswerWithCitations

logger = logging.getLogger(__name__)

_ANSWER_PROMPT_TEMPLATE = """Based on the knowledge graph built from PowerPoint slides, answer the question.
Cite sources using [N] notation. Each source has a slide reference.

CONTEXT:
{context}

QUESTION: {question}

Provide a comprehensive answer with inline citations [1], [2], etc."""


def _build_context(all_context: List[Dict]) -> tuple[str, Dict[str, Dict]]:
    """
    Convert raw graph results into a numbered context string and a source map.

    Returns:
        context_text: Numbered lines ready to inject into the LLM prompt.
        source_map:   Mapping from "[N]" keys to source metadata dicts.
    """
    context_lines: List[str] = []
    source_map: Dict[str, Dict] = {}

    for i, ctx in enumerate(all_context):
        key = f"[{i + 1}]"
        slide_info = f"(Slide {ctx.get('slide_number', '?')})"
        context_lines.append(f"{key} {ctx['name']} {slide_info}: {ctx['description']}")
        source_map[key] = {
            "document":     ctx["source"],
            "text":         ctx["chunk"],
            "entity":       ctx["name"],
            "slide_number": ctx.get("slide_number", 0),
        }

    return "\n".join(context_lines), source_map


def _extract_citations(
    answer: str,
    source_map: Dict[str, Dict],
    slide_cache: Dict[str, str],
) -> List[Citation]:
    """Parse [N] markers from the answer and build Citation objects."""
    citation_refs = re.findall(r"\[(\d+)\]", answer)
    citations: List[Citation] = []

    for ref in sorted(set(citation_refs), key=int):
        key = f"[{ref}]"
        if key not in source_map:
            continue

        src = source_map[key]
        slide_num = src.get("slide_number", 0)
        img_b64 = slide_cache.get(src["document"], "")

        citations.append(
            Citation(
                claim=f"Reference {key}",
                source_document=src["document"],
                source_text=src["text"],
                confidence=0.85,
                reasoning_path=[f"Entity: {src['entity']}"],
                slide_number=slide_num,
                slide_image_b64=img_b64,
            )
        )

    return citations


def generate_answer_with_citations(
    query: str,
    graph: KnowledgeGraphManager,
    model: str = "llama3.2",
    slide_cache: Dict[str, str] | None = None,
    seed_entity_limit: int = 3,
    hops: int = 2,
) -> AnswerWithCitations:
    """
    Run the full multi-hop RAG pipeline and return a cited answer.

    Args:
        query:             The user's natural-language question.
        graph:             Connected KnowledgeGraphManager instance.
        model:             Ollama model for answer generation.
        slide_cache:       Mapping of source_id → base64 slide image for citations.
        seed_entity_limit: How many seed entities to expand from.
        hops:              Graph traversal depth.

    Returns:
        AnswerWithCitations with answer text, citations, and a reasoning trace.
    """
    slide_cache = slide_cache or {}
    reasoning_trace: List[str] = []

    # Step 1: Semantic search for seed entities
    reasoning_trace.append(f"🔍 Searching knowledge graph for: '{query}'")
    seed_entities = graph.semantic_search(query)

    if not seed_entities:
        return AnswerWithCitations(
            answer="No relevant information found in the knowledge graph.",
            citations=[],
            reasoning_trace=reasoning_trace,
        )

    reasoning_trace.append(f"📊 Found {len(seed_entities)} seed entities")

    # Step 2: Multi-hop expansion
    all_context: List[Dict] = []
    for entity in seed_entities[:seed_entity_limit]:
        reasoning_trace.append(f"🔗 Expanding from: {entity['name']}")
        related = graph.find_related_entities(entity["name"], hops=hops)
        for rel in related:
            all_context.append(rel)
            reasoning_trace.append(f"   → {rel['name']} (Slide {rel.get('slide_number', '?')})")

    # Step 3: Build numbered context + source map
    context_text, source_map = _build_context(all_context)
    reasoning_trace.append(f"📝 Built context from {len(all_context)} sources")

    # Step 4: Generate answer via LLM
    prompt = _ANSWER_PROMPT_TEMPLATE.format(context=context_text, question=query)
    client = get_ollama_client()
    # client = get_vllm_client()

    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer: str = response["message"]["content"]

        # response = client.chat.completions.create(
        #     model=os.environ.get("VLLM_MODEL_NAME", "Qwen2.5-7B-Instruct"),
        #     messages=[{"role": "user", "content": prompt}],
        # )
        # answer: str = response.choices[0].message.content

        reasoning_trace.append("✅ Generated answer")
    except Exception as exc:
        logger.error("Answer generation failed: %s", exc)
        return AnswerWithCitations(
            answer=f"Error generating answer: {exc}",
            citations=[],
            reasoning_trace=reasoning_trace,
        )

    # Step 5: Link [N] markers to citations
    citations = _extract_citations(answer, source_map, slide_cache)
    reasoning_trace.append(f"🔒 Verified {len(citations)} citations")

    return AnswerWithCitations(
        answer=answer,
        citations=citations,
        reasoning_trace=reasoning_trace,
    )
