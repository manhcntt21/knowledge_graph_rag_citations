"""
Models for RAG query responses and citation tracking.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Citation:
    """
    A single verifiable source reference linked to a claim in the answer.

    Attributes:
        claim:           The specific claim this citation supports.
        source_document: Source identifier (pdf_stem::slide_N).
        source_text:     Raw text chunk from the source.
        confidence:      Confidence score in [0.0, 1.0].
        reasoning_path:  Chain of entities/hops that led to this citation.
        slide_number:    Slide number in the original PDF.
        slide_image_b64: Base64-encoded PNG thumbnail for visual display.
    """
    claim: str
    source_document: str
    source_text: str
    confidence: float
    reasoning_path: List[str]
    slide_number: int = 0
    slide_image_b64: str = ""


@dataclass
class AnswerWithCitations:
    """
    The complete output of a RAG query: answer text + supporting citations.

    Attributes:
        answer:          Final answer text with inline [N] citation markers.
        citations:       List of Citation objects matching the [N] markers.
        reasoning_trace: Step-by-step log of graph traversal for explainability.
    """
    answer: str
    citations: List[Citation]
    reasoning_trace: List[str] = field(default_factory=list)
