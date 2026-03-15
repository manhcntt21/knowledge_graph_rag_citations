"""
Entity & Relationship extraction via LLM.

Given a processed slide, sends its full content (raw text + vision description)
to an Ollama model and parses the JSON response into domain objects.
"""

import hashlib
import json
import logging
from typing import List, Tuple

from knowledge_graph_rag_citations.llm.client import get_ollama_client
from knowledge_graph_rag_citations.models import Entity, Relationship

# pdf_slide_processor lives at project root (not inside the package)
from knowledge_graph_rag_citations.pdf import SlideContent

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT_TEMPLATE = """Analyze this PowerPoint slide content and extract structured information.

SLIDE SOURCE: {source_id}

CONTENT:
{content}

Extract:
1. KEY ENTITIES: people, organizations, concepts, technologies, data points, metrics
2. RELATIONSHIPS between entities

For charts/graphs/diagrams: extract the data entities they represent
(e.g., "Q3 Revenue: $5M", "Product A outperforms Product B")

Respond ONLY in JSON:
{{
  "entities": [
    {{"name": "...", "type": "PERSON|ORGANIZATION|CONCEPT|TECHNOLOGY|METRIC|EVENT|LOCATION", "description": "..."}}
  ],
  "relationships": [
    {{"source": "...", "target": "...", "type": "...", "description": "..."}}
  ]
}}"""


def _build_entity(raw: dict, slide: SlideContent, content_preview: str) -> Entity:
    entity_id = hashlib.md5(
        f"{raw['name']}_{slide.source_id}".encode()
    ).hexdigest()[:12]

    return Entity(
        id=entity_id,
        name=raw["name"],
        entity_type=raw.get("type", "CONCEPT"),
        description=raw.get("description", ""),
        source_doc=slide.source_id,
        source_chunk=content_preview,
        slide_number=slide.slide_number,
        slide_image_b64=slide.image_base64,
    )


def _build_relationship(raw: dict, slide: SlideContent) -> Relationship:
    return Relationship(
        source=raw["source"],
        target=raw["target"],
        relation_type=raw.get("type", "RELATED_TO"),
        description=raw.get("description", ""),
        source_doc=slide.source_id,
        slide_number=slide.slide_number,
    )


def extract_entities_from_slide(
    slide: SlideContent,
    model: str = "llama3.2",
) -> Tuple[List[Entity], List[Relationship]]:
    """
    Extract entities and relationships from a single slide using an Ollama model.

    The slide's *full_content* property combines raw PDF text with the vision
    LLM description, so both textual and visual information are captured.

    Args:
        slide: Processed slide with text + vision description.
        model: Ollama model name to use for extraction.

    Returns:
        A tuple (entities, relationships) of domain objects ready for Neo4j.
    """
    content = slide.full_content
    content_preview = content[:300] + "..."

    prompt = _EXTRACTION_PROMPT_TEMPLATE.format(
        source_id=slide.source_id,
        content=content,
    )

    client = get_ollama_client()
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
        )
        data = json.loads(response["message"]["content"])
    except Exception as exc:
        logger.warning("Slide %d extraction failed: %s", slide.slide_number, exc)
        return [], []

    entities = [
        _build_entity(e, slide, content_preview)
        for e in data.get("entities", [])
    ]
    relationships = [
        _build_relationship(r, slide)
        for r in data.get("relationships", [])
    ]

    return entities, relationships


def resolve_entities(
    all_entities: List[Entity],
    all_rels: List[Relationship],
) -> Tuple[List[Entity], List[Relationship]]:
    """
    Gộp các entity trùng tên từ nhiều slide thành 1 node duy nhất.
    Cập nhật relationships trỏ đúng về canonical entity.

    Chiến lược:
    - Canonical entity = entity xuất hiện đầu tiên (slide nhỏ nhất)
    - Các entity trùng tên từ slide sau → merge vào canonical
    - source_chunk được gộp lại để giữ context đầy đủ
    - Relationships được remap về canonical name
    """
    # Bước 1: Tìm canonical entity cho mỗi tên (normalize về lowercase)
    canonical: dict[str, Entity] = {}   # normalized_name → entity đại diện
    name_map:  dict[str, str]    = {}   # name_normalized gốc → canonical name_normalized

    # Bước 1: Tìm canonical entity cho mỗi name_normalized
    for entity in sorted(all_entities, key=lambda e: e.slide_number):
        normalized = entity.name_normalized
        if normalized not in canonical:
            canonical[normalized] = entity
            name_map[normalized] = normalized
        else:
            # Merge: gộp source_chunk để giữ context từ nhiều slide
            existing = canonical[normalized]
            if entity.source_chunk not in existing.source_chunk:
                existing.source_chunk += f" | [Slide {entity.slide_number}] {entity.source_chunk}"
            name_map[normalized] = normalized

    resolved_entities = list(canonical.values())

    # Bước 2: Remap relationships về canonical name
    resolved_rels: List[Relationship] = []
    seen_rels: set[tuple] = set()

    for rel in all_rels:
        # Normalize source/target rồi map về canonical
        source_normalized = rel.source.strip().lower()
        target_normalized = rel.target.strip().lower()

        canonical_source = name_map.get(source_normalized, source_normalized)
        canonical_target = name_map.get(target_normalized, target_normalized)


        # Bỏ self-loop sau khi remap
        if canonical_source == canonical_target:
            continue

        # Dedup relationship
        key = (canonical_source, canonical_target, rel.relation_type)
        if key in seen_rels:
            continue
        seen_rels.add(key)

        resolved_rels.append(Relationship(
            source=canonical_source,
            target=canonical_target,
            relation_type=rel.relation_type,
            description=rel.description,
            source_doc=rel.source_doc,
            slide_number=rel.slide_number,
        ))

    return resolved_entities, resolved_rels