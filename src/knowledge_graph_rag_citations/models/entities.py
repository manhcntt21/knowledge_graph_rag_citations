"""
Core domain models for graph entities and relationships.
"""

from dataclasses import dataclass, field


@dataclass
class Entity:
    """
    A node in the Knowledge Graph, extracted from a document/slide.

    Attributes:
        id:             Unique hash-based identifier.
        name:           Display name of the entity.
        entity_type:    Category (PERSON, ORGANIZATION, CONCEPT, TECHNOLOGY, METRIC, EVENT, LOCATION).
        description:    Short description extracted by LLM.
        source_doc:     Source identifier in the format "<pdf_stem>::slide_<N>".
        source_chunk:   Truncated raw text that was used for extraction.
        slide_number:   1-indexed slide number the entity came from.
        slide_image_b64: Base64-encoded PNG thumbnail of the source slide.
        name_normalized: Normalized name for matching (lowercase).
    """
    id: str
    name: str
    entity_type: str
    description: str
    source_doc: str
    source_chunk: str
    name_normalized: str = ""
    slide_number: int = 0
    slide_image_b64: str = ""

    def __post_init__(self):
        if not self.name_normalized:
            self.name_normalized = self.name.strip().lower()

@dataclass
class Relationship:
    """
    A directed edge between two entities in the Knowledge Graph.

    Attributes:
        source:         Name of the source entity.
        target:         Name of the target entity.
        relation_type:  Semantic label (e.g. "works_for", "created", "uses").
        description:    Human-readable explanation of the relationship.
        source_doc:     Source identifier where this relationship was found.
        slide_number:   Slide number where the relationship was found.
    """
    source: str
    target: str
    relation_type: str
    description: str
    source_doc: str
    slide_number: int = 0
