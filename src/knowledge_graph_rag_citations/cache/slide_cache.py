"""
Slide thumbnail cache — persists base64 slide images across Streamlit sessions.

Each PDF file gets its own JSON file on disk so thumbnails survive server
restarts without re-processing the entire PDF.

Layout on disk:
    .slide_cache/
        presentation_a.json   # { "presentation_a::slide_1": "<b64>", ... }
        presentation_b.json
"""

import json
import logging
import pathlib
from typing import Dict

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = pathlib.Path(".slide_cache")


class SlideCache:
    """
    Read/write slide thumbnail cache backed by per-PDF JSON files.

    Args:
        cache_dir: Directory where JSON files are stored.
                   Created automatically if it does not exist.
    """

    def __init__(self, cache_dir: pathlib.Path = _DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = pathlib.Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _json_path(self, pdf_filename: str) -> pathlib.Path:
        stem = pathlib.Path(pdf_filename).stem
        return self.cache_dir / f"{stem}.json"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, pdf_filename: str, data: Dict[str, str]) -> None:
        """
        Persist the in-memory slide cache for one PDF to disk.

        Args:
            pdf_filename: Filename (or stem) of the source PDF.
            data:         Mapping of source_id → base64 PNG string.
        """
        path = self._json_path(pdf_filename)
        try:
            path.write_text(json.dumps(data))
            logger.debug("Saved slide cache → %s (%d entries)", path, len(data))
        except OSError as exc:
            logger.error("Could not write slide cache %s: %s", path, exc)

    def load(self, pdf_filename: str) -> Dict[str, str]:
        """
        Load the slide cache for one PDF from disk.

        Returns:
            Mapping of source_id → base64 PNG string, or {} if not cached.
        """
        path = self._json_path(pdf_filename)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read slide cache %s: %s", path, exc)
            return {}

    def load_all(self, pdf_filenames: list[str]) -> Dict[str, str]:
        """
        Merge slide caches for multiple PDFs into a single dict.

        Useful for restoring the full session cache on startup.
        """
        merged: Dict[str, str] = {}
        for name in pdf_filenames:
            merged.update(self.load(name))
        return merged

    def list_cached_pdfs(self) -> list[pathlib.Path]:
        """Return all PDF files that have a corresponding cache entry on disk."""
        return sorted(self.cache_dir.glob("*.pdf"))
