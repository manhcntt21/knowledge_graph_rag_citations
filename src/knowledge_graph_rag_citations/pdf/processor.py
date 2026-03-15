"""
PDF Slide Processor with Multimodal Support

Converts PDF slides (from PowerPoint) into structured content:
- Renders each page/slide as an image
- Uses Vision LLM to extract text AND describe images/charts/diagrams
- Returns slide-level content with metadata for Knowledge Graph ingestion

Dependencies:
    pip install pymupdf pillow ollama anthropic openai
"""

import base64
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from PIL import Image
except ImportError:
    Image = None


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class SlideContent:
    """Represents fully processed content from a single slide."""
    slide_number: int  # 1-indexed
    pdf_filename: str
    raw_text: str  # Direct text extracted from PDF
    vision_description: str  # LLM-generated description of the full slide
    image_descriptions: list  # List of image/chart descriptions found on slide
    has_images: bool
    image_base64: str  # Base64 of the slide rendered as PNG (for citations)

    @property
    def source_id(self) -> str:
        """Unique citation ID: filename::slide_N"""
        name = Path(self.pdf_filename).stem
        return f"{name}::slide_{self.slide_number}"

    @property
    def full_content(self) -> str:
        """Combined content for entity extraction."""
        parts = [f"[Slide {self.slide_number}]"]
        if self.raw_text.strip():
            parts.append(f"Text: {self.raw_text.strip()}")
        if self.vision_description:
            parts.append(f"Visual Content: {self.vision_description}")
        for i, img_desc in enumerate(self.image_descriptions, start=1):
            if img_desc:
                parts.append(f"Visual Element {i}: {img_desc}")
        return "\n".join(parts)


@dataclass
class ProcessedPDF:
    """Result of processing an entire PDF file."""
    filename: str
    total_slides: int
    slides: list  # List[SlideContent]
    processing_errors: list = field(default_factory=list)


# ============================================================================
# PDF Renderer
# ============================================================================

def render_slide_to_image(pdf_path: str, page_number: int, dpi: int = 150) -> Optional[str]:
    """
    Render a single PDF page to a base64 PNG image.

    Args:
        pdf_path: Path to the PDF file
        page_number: 0-indexed page number
        dpi: Resolution for rendering (150 is good balance of quality/speed)

    Returns:
        Base64-encoded PNG string, or None on error
    """
    if fitz is None:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

    doc = fitz.open(pdf_path)
    page = doc[page_number]

    # Render at specified DPI
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)

    img_bytes = pix.tobytes("png")
    doc.close()

    return base64.b64encode(img_bytes).decode("utf-8")


def extract_text_from_slide(pdf_path: str, page_number: int) -> str:
    """Extract raw text from a PDF page using PyMuPDF."""
    if fitz is None:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

    doc = fitz.open(pdf_path)
    page = doc[page_number]
    text = page.get_text("text")
    doc.close()
    return text


def slide_has_images(pdf_path: str, page_number: int) -> bool:
    """Check if a slide contains embedded images."""
    if fitz is None:
        return False

    doc = fitz.open(pdf_path)
    page = doc[page_number]
    image_list = page.get_images(full=True)
    doc.close()
    return len(image_list) > 0


# ============================================================================
# Embedded Image Extractor
# ============================================================================

def extract_embedded_images(pdf_path: str, page_number: int) -> list[str]:
    """
    Crop và trả về từng embedded image object trên một slide dưới dạng base64 PNG.

    Mỗi phần tử trong list tương ứng với 1 image/chart/diagram riêng biệt
    được nhúng vào slide (không phải toàn bộ slide render).

    Args:
        pdf_path:    Đường dẫn tới file PDF.
        page_number: 0-indexed số trang.

    Returns:
        List base64 PNG string, mỗi phần tử là 1 embedded image.
        Trả về [] nếu không có image hoặc lỗi.
    """
    if fitz is None:
        return []

    results = []
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_number]
        image_list = page.get_images(full=True)

        for img_info in image_list:
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]

                # Chuẩn hoá về PNG qua Pillow nếu có
                if Image is not None:
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    img_bytes = buf.getvalue()

                results.append(base64.b64encode(img_bytes).decode("utf-8"))
            except Exception:
                continue  # bỏ qua image lỗi, tiếp tục cái khác

        doc.close()
    except Exception:
        # TODO: log error
        pass

    return results


# ============================================================================
# Per-image description helpers
# ============================================================================

def _describe_image_ollama(
        img_b64: str,
        slide_number: int,
        image_index: int,
        model: str,
        ollama_host: str,
) -> str:
    try:
        from ollama import Client
        client = Client(host=ollama_host)
        response = client.chat(
            model=model,
            messages=[{
                "role": "user",
                "content": (
                    f"This is visual element #{image_index} extracted from slide {slide_number} "
                    f"of a PowerPoint presentation.\n\n"
                    "Describe it in detail:\n"
                    "1. TYPE: chart / diagram / table / photo / illustration?\n"
                    "2. DATA: key values, trends, comparisons, labels, axes\n"
                    "3. STRUCTURE: components and relationships shown\n"
                    "4. KEY INSIGHT: main takeaway\n\n"
                    "Be specific — output will be used for knowledge graph extraction."
                ),
                "images": [img_b64],
            }]
        )
        return response["message"]["content"]
    except Exception as e:
        return f"[Image {image_index} description failed: {e}]"


def _describe_image_claude(
        img_b64: str,
        slide_number: int,
        image_index: int,
        api_key: Optional[str],
) -> str:
    try:
        import anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not set")
        client = anthropic.Anthropic(api_key=key)
        message = client.messages.create(
            model="claude-opus-4-20250514",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_b64},
                    },
                    {
                        "type": "text",
                        "text": (
                            f"This is visual element #{image_index} from slide {slide_number}.\n\n"
                            "Describe:\n"
                            "1. TYPE: chart / diagram / table / photo?\n"
                            "2. DATA: values, trends, labels, axes\n"
                            "3. STRUCTURE: components, relationships\n"
                            "4. KEY INSIGHT\n\n"
                            "Be specific for knowledge graph extraction."
                        ),
                    },
                ],
            }]
        )
        return message.content[0].text
    except Exception as e:
        return f"[Image {image_index} description failed: {e}]"


def _describe_image_openai(
        img_b64: str,
        slide_number: int,
        image_index: int,
        api_key: Optional[str],
) -> str:
    try:
        from openai import OpenAI
        key = api_key or os.environ.get("OPENAI_API_KEY")
        client = OpenAI(api_key=key)
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Visual element #{image_index} from slide {slide_number}.\n\n"
                            "Describe:\n"
                            "1. TYPE\n2. DATA (values, labels)\n"
                            "3. STRUCTURE\n4. KEY INSIGHT\n\n"
                            "Be specific for knowledge graph extraction."
                        ),
                    },
                ],
            }]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[Image {image_index} description failed: {e}]"


def describe_embedded_images(
        pdf_path: str,
        page_number: int,
        slide_number: int,
        vision_backend: str,
        vision_model: str = "llava",
        ollama_host: str = "http://localhost:11434",
        api_key: Optional[str] = None,
) -> list[str]:
    """
    Crop từng embedded image trên slide và mô tả riêng từng cái.

    Returns:
        List[str] — mỗi phần tử là mô tả của 1 image/chart/diagram.
        Trả về [] nếu slide không có embedded image.
    """
    images_b64 = extract_embedded_images(pdf_path, page_number)
    if not images_b64:
        return []

    descriptions = []
    for idx, img_b64 in enumerate(images_b64, start=1):
        if vision_backend == "ollama_llava_crop":
            desc = _describe_image_ollama(img_b64, slide_number, idx, vision_model, ollama_host)
        elif vision_backend == "claude":
            desc = _describe_image_claude(img_b64, slide_number, idx, api_key)
        elif vision_backend == "openai":
            desc = _describe_image_openai(img_b64, slide_number, idx, api_key)
        else:
            desc = ""
        descriptions.append(desc)

    return descriptions


# ============================================================================
# Vision LLM Backends
# ============================================================================

def describe_slide_with_ollama(
        image_base64: str,
        slide_number: int,
        model: str = "llava",
        ollama_host: str = "http://localhost:11434"
) -> str:
    """
    Use Ollama (local) vision model to describe a slide.
    Requires llava or similar multimodal model.
    """
    try:
        from ollama import Client
        client = Client(host=ollama_host)

        response = client.chat(
            model=model,
            messages=[{
                "role": "user",
                "content": f"""You are analyzing slide {slide_number} from a PowerPoint presentation saved as PDF.

Please provide a comprehensive description including:
1. MAIN TOPIC: What is the main topic/title of this slide?
2. TEXT CONTENT: All visible text (bullet points, labels, annotations)
3. VISUAL ELEMENTS: Describe any charts, graphs, diagrams, tables, or images
   - For charts: type, axes, data trends, key values
   - For diagrams: structure, components, relationships shown
   - For tables: headers and key data
4. KEY INSIGHTS: Main takeaways from this slide

Be thorough - this description will be used to build a knowledge graph.""",
                "images": [image_base64]
            }]
        )
        return response["message"]["content"]
    except Exception as e:
        return f"[Vision description failed: {e}]"


def describe_slide_with_claude(
        image_base64: str,
        slide_number: int,
        api_key: Optional[str] = None
) -> str:
    """
    Use Claude claude-opus-4-20250514 (Anthropic) to describe a slide.
    Better quality but requires API key.
    """
    try:
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        client = anthropic.Anthropic(api_key=key)

        message = client.messages.create(
            model="claude-opus-4-20250514",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_base64,
                        }
                    },
                    {
                        "type": "text",
                        "text": f"""Analyze slide {slide_number} from a PowerPoint presentation (saved as PDF).

Provide a structured description:
1. TITLE/TOPIC: Main slide title
2. TEXT: All bullet points, labels, captions verbatim
3. VISUALS: For each chart/graph/diagram/image:
   - Type and purpose
   - Data shown (values, trends, comparisons)
   - Relationships or flow depicted
4. KEY ENTITIES: People, organizations, concepts, technologies mentioned
5. MAIN INSIGHT: The core message of this slide

Be specific and thorough for knowledge graph extraction."""
                    }
                ]
            }]
        )
        return message.content[0].text
    except Exception as e:
        return f"[Claude vision failed: {e}]"


def describe_slide_with_openai(
        image_base64: str,
        slide_number: int,
        api_key: Optional[str] = None
) -> str:
    """Use OpenAI GPT-4V to describe a slide."""
    try:
        from openai import OpenAI

        key = api_key or os.environ.get("OPENAI_API_KEY")
        client = OpenAI(api_key=key)

        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": f"""Analyze slide {slide_number} from a PowerPoint presentation.

Provide:
1. TITLE/TOPIC
2. ALL TEXT (verbatim)
3. VISUAL ELEMENTS (charts, diagrams, images - describe data, structure, relationships)
4. KEY ENTITIES (people, orgs, concepts, technologies)
5. MAIN INSIGHT

Be thorough for knowledge graph extraction."""
                    }
                ]
            }]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[OpenAI vision failed: {e}]"


# ============================================================================
# Main PDF Processor
# ============================================================================

VISION_BACKENDS = {
    "ollama_llava":      "Ollama LLaVA - Full slide (local, free)",
    "ollama_llava_crop": "Ollama LLaVA - Crop images (local, free)",  # ← thêm
    "claude":            "Claude Opus (API, best quality)",
    "openai":            "OpenAI GPT-4o (API)",
    "text_only":         "Text only (no vision, fast)",
}


def process_pdf_slides(
        pdf_path: str,
        vision_backend: str = "ollama_llava",
        vision_model: str = "llava",
        ollama_host: str = "http://localhost:11434",
        api_key: Optional[str] = None,
        dpi: int = 150,
        slide_range: Optional[tuple] = None,  # (start, end) 1-indexed, inclusive
        progress_callback=None,
) -> ProcessedPDF:
    """
    Process all slides in a PDF file, extracting text and visual content.

    Args:
        pdf_path: Path to PDF file
        vision_backend: One of 'ollama_llava', 'claude', 'openai', 'text_only'
        vision_model: Model name for Ollama (e.g., 'llava', 'llava:13b')
        ollama_host: Ollama server URL
        api_key: API key for Claude/OpenAI backends
        dpi: Rendering resolution (higher = better quality, slower)
        slide_range: Optional (start, end) to process subset of slides
        progress_callback: Optional callable(current, total, message)

    Returns:
        ProcessedPDF with all slide content
    """
    if fitz is None:
        raise ImportError("PyMuPDF required: pip install pymupdf")

    pdf_path = str(pdf_path)
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    doc.close()

    # Determine slide range
    if slide_range:
        start_idx = max(0, slide_range[0] - 1)
        end_idx = min(total_pages - 1, slide_range[1] - 1)
    else:
        start_idx = 0
        end_idx = total_pages - 1

    slides = []
    errors = []

    for page_idx in range(start_idx, end_idx + 1):
        slide_num = page_idx + 1

        if progress_callback:
            progress_callback(
                slide_num - start_idx,
                end_idx - start_idx + 1,
                f"Processing slide {slide_num}/{total_pages}..."
            )

        try:
            # 1. Extract raw text
            raw_text = extract_text_from_slide(pdf_path, page_idx)

            # 2. Check for images
            has_imgs = slide_has_images(pdf_path, page_idx)

            # 3. Render slide to image
            img_b64 = render_slide_to_image(pdf_path, page_idx, dpi=dpi)

            # 4. Vision description — toàn slide + từng embedded image riêng
            vision_desc = ""
            img_descriptions = []

            if vision_backend == "text_only":
                vision_desc = raw_text
            elif img_b64:
                # 4a. Mô tả toàn bộ slide (layout, text, context tổng quan)
                if vision_backend == "ollama_llava":
                    vision_desc = describe_slide_with_ollama(
                        img_b64, slide_num, vision_model, ollama_host
                    )
                elif vision_backend == "claude":
                    vision_desc = describe_slide_with_claude(img_b64, slide_num, api_key)
                elif vision_backend == "openai":
                    vision_desc = describe_slide_with_openai(img_b64, slide_num, api_key)

                # 4b. Crop và mô tả riêng từng embedded image/chart/diagram
                # TODO: bổ sung các model khác sau
                if has_imgs and vision_backend == "ollama_llava_crop":
                    img_descriptions = describe_embedded_images(
                        pdf_path=pdf_path,
                        page_number=page_idx,
                        slide_number=slide_num,
                        vision_backend=vision_backend,
                        vision_model=vision_model,
                        ollama_host=ollama_host,
                        api_key=api_key,
                    )
                else:
                    img_descriptions = [vision_desc]

            slide = SlideContent(
                slide_number=slide_num,
                pdf_filename=os.path.basename(pdf_path),
                raw_text=raw_text,
                vision_description=vision_desc,
                image_descriptions=img_descriptions,
                has_images=has_imgs,
                image_base64=img_b64 or "",
            )
            slides.append(slide)

        except Exception as e:
            error_msg = f"Slide {slide_num}: {e}"
            errors.append(error_msg)
            # Add a minimal slide entry so we don't lose the slide number
            slides.append(SlideContent(
                slide_number=slide_num,
                pdf_filename=os.path.basename(pdf_path),
                raw_text="",
                vision_description=f"[Processing error: {e}]",
                image_descriptions=[],
                has_images=False,
                image_base64="",
            ))

    return ProcessedPDF(
        filename=os.path.basename(pdf_path),
        total_slides=total_pages,
        slides=slides,
        processing_errors=errors,
    )


# ============================================================================
# Utility: Preview slide content
# ============================================================================

def preview_processed_pdf(result: ProcessedPDF, max_slides: int = 5) -> str:
    """Generate a text preview of processed slides."""
    lines = [
        f"📄 File: {result.filename}",
        f"📊 Total slides: {result.total_slides}",
        f"✅ Processed: {len(result.slides)}",
        f"⚠️  Errors: {len(result.processing_errors)}",
        "=" * 60,
    ]

    for slide in result.slides[:max_slides]:
        lines.append(f"\n--- Slide {slide.slide_number} {'🖼️' if slide.has_images else '📝'} ---")
        lines.append(f"Source ID: {slide.source_id}")
        if slide.raw_text.strip():
            lines.append(f"Raw text (first 200 chars): {slide.raw_text.strip()[:200]}...")
        if slide.vision_description:
            lines.append(f"Vision description (first 300 chars): {slide.vision_description[:300]}...")

    if len(result.slides) > max_slides:
        lines.append(f"\n... and {len(result.slides) - max_slides} more slides")

    return "\n".join(lines)