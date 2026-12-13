"""OCR of pictures embedded in documents (DOCX/PPTX/XLSX, and PDF pictures).

Docling OCRs scanned pages and bitmap regions of PDFs itself. Pictures inside
Office documents are not OCR'd by Docling, and text inside PDF pictures
(screenshots, scanned forms, charts) is not exported as text. This module
OCRs those pictures with EasyOCR and inserts the recognised text right after
the picture, so it ends up in the right chunk with the right page number.
"""

from typing import List, Optional
import logging
import threading

import numpy as np

from config import settings

logger = logging.getLogger(__name__)

IMAGE_TEXT_PREFIX = "[Hình ảnh]"


class PictureOCR:
    """Lazy EasyOCR reader shared by all ingestions."""

    def __init__(
        self,
        langs: Optional[List[str]] = None,
        min_image_px: int = settings.OCR_MIN_IMAGE_PX,
        min_chars: int = settings.OCR_MIN_CHARS,
    ):
        self.langs = langs or settings.ocr_langs or ["en"]
        self.min_image_px = min_image_px
        self.min_chars = min_chars
        self._reader = None
        self._lock = threading.Lock()

    @property
    def reader(self):
        if self._reader is None:
            import easyocr  # heavy import, only when needed

            from pipeline.embeddings import resolve_device

            use_gpu = resolve_device(settings.EMBEDDING_DEVICE) == "cuda"
            logger.info(f"Loading EasyOCR reader {self.langs} (gpu={use_gpu})")
            self._reader = easyocr.Reader(self.langs, gpu=use_gpu, verbose=False)
        return self._reader

    def read_text(self, image) -> str:
        """OCR a PIL image; returns paragraphs joined by newlines."""
        if image is None or min(image.size) < self.min_image_px:
            return ""
        array = np.array(image.convert("RGB"))
        with self._lock:
            lines = self.reader.readtext(array, detail=0, paragraph=True)
        text = "\n".join(line.strip() for line in lines if line and line.strip())
        return text if len(text) >= self.min_chars else ""

    def enrich_document(self, doc) -> int:
        """OCR every picture without text and insert the text after it. Returns #pictures OCR'd."""
        from docling_core.types.doc import DocItemLabel

        count = 0
        for picture in list(doc.pictures):
            if self._has_text_children(doc, picture):
                continue
            try:
                image = picture.get_image(doc)
            except Exception as e:
                logger.debug(f"Cannot read picture {picture.self_ref}: {e}")
                continue
            text = self.read_text(image)
            if not text:
                continue
            prov = picture.prov[0] if picture.prov else None
            doc.insert_text(sibling=picture, label=DocItemLabel.TEXT, text=f"{IMAGE_TEXT_PREFIX} {text}", prov=prov, after=True)
            count += 1
        if count:
            logger.info(f"OCR'd text from {count} picture(s)")
        return count

    @staticmethod
    def _has_text_children(doc, picture) -> bool:
        for ref in picture.children:
            item = ref.resolve(doc)
            if getattr(item, "text", "").strip():
                return True
        return False
