"""Document conversion with Docling (one converter, models loaded once).

Every input format ends up as a ``DoclingDocument`` (structure: headings,
paragraphs, lists, tables, pictures + page provenance), which the chunker
consumes uniformly.

- PDF: native text layer via docling-parse; layout analysis; TableFormer tables;
  OCR (EasyOCR vi+en by default) only where needed: bitmap regions or whole
  scanned pages, so mixed text/scanned PDFs are handled page by page.
- Images (PNG/JPG/TIFF...): OCR pipeline.
- DOCX/PPTX/XLSX/CSV/MD: structural backends; pictures are OCR'd afterwards.
- HTML: main content extracted with trafilatura (see web.py), then Markdown.
- TXT: read as Markdown.
- DOC/ODT/RTF/PPT/XLS: converted with LibreOffice when it is installed.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional
import logging
import subprocess
import tempfile
import threading
import time

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    OcrAutoOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
    TableFormerMode,
    TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling_core.types.doc import DocItemLabel, DoclingDocument

from config import settings
from pipeline.embeddings import resolve_device
from pipeline.ingestion.formats import LEGACY_OFFICE, PICTURE_OCR_TYPES, soffice_path
from pipeline.ingestion.ocr import PictureOCR
from pipeline.ingestion.web import extract_main_content

logger = logging.getLogger(__name__)

TESSERACT_CODES = {"vi": "vie", "en": "eng", "fr": "fra", "de": "deu", "ja": "jpn", "zh": "chi_sim", "ko": "kor"}


@dataclass
class ConversionResult:
    document: DoclingDocument
    title: Optional[str]
    num_pages: int
    ocr_images: int
    seconds: float


def _ocr_options():
    engine = settings.OCR_ENGINE.lower()
    langs = settings.ocr_langs
    force = settings.OCR_FORCE_FULL_PAGE
    if engine == "easyocr":
        return EasyOcrOptions(lang=langs or ["en"], force_full_page_ocr=force)
    if engine == "tesseract":
        return TesseractCliOcrOptions(lang=[TESSERACT_CODES.get(l, l) for l in langs] or ["eng"], force_full_page_ocr=force)
    if engine == "rapidocr":
        return RapidOcrOptions(force_full_page_ocr=force)
    if engine == "auto":
        return OcrAutoOptions(force_full_page_ocr=force)
    raise ValueError(f"Unknown OCR_ENGINE '{settings.OCR_ENGINE}' (easyocr | tesseract | rapidocr | auto)")


def _accelerator() -> AcceleratorOptions:
    device = {"cuda": AcceleratorDevice.CUDA, "mps": AcceleratorDevice.MPS}.get(
        resolve_device(settings.EMBEDDING_DEVICE), AcceleratorDevice.CPU
    )
    return AcceleratorOptions(num_threads=settings.INGEST_NUM_THREADS, device=device)


def document_title(doc: DoclingDocument) -> Optional[str]:
    """The document's title item, else its first heading."""
    first_heading = None
    for item, _level in doc.iterate_items():
        label = getattr(item, "label", None)
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        if label == DocItemLabel.TITLE:
            return text[:200]
        if label == DocItemLabel.SECTION_HEADER and first_heading is None:
            first_heading = text[:200]
    return first_heading


class DocumentConverterService:
    """Thread-safe wrapper: Docling pipelines are created once and reused."""

    def __init__(self):
        self._converter: Optional[DocumentConverter] = None
        self._lock = threading.Lock()
        self.picture_ocr = PictureOCR()

    def _build(self) -> DocumentConverter:
        pdf_options = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=_ocr_options(),
            do_table_structure=True,
            table_structure_options=TableStructureOptions(
                mode=TableFormerMode.FAST if settings.TABLE_MODE.lower() == "fast" else TableFormerMode.ACCURATE,
                do_cell_matching=True,
            ),
            # Picture crops are needed to OCR text inside figures/screenshots
            generate_picture_images=settings.OCR_IMAGES_IN_DOCS,
            images_scale=2.0 if settings.OCR_IMAGES_IN_DOCS else 1.0,
            accelerator_options=_accelerator(),
            document_timeout=settings.DOCUMENT_TIMEOUT_S or None,
        )
        logger.info(
            f"Docling converter: OCR={settings.OCR_ENGINE}{settings.ocr_langs}, tables={settings.TABLE_MODE}, "
            f"device={pdf_options.accelerator_options.device}"
        )
        return DocumentConverter(
            allowed_formats=[
                InputFormat.PDF, InputFormat.IMAGE, InputFormat.DOCX, InputFormat.PPTX,
                InputFormat.XLSX, InputFormat.CSV, InputFormat.HTML, InputFormat.MD,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_options),
            },
        )

    @property
    def converter(self) -> DocumentConverter:
        if self._converter is None:
            self._converter = self._build()
        return self._converter

    # --------------------------------------------------------------- public
    def convert_file(self, path: str, file_type: str, name: Optional[str] = None) -> ConversionResult:
        name = name or Path(path).name
        suffix = Path(path).suffix.lower()
        if file_type == "txt":
            return self.convert_markdown(Path(path).read_text(encoding="utf-8", errors="replace"), name=name)
        if file_type == "html":
            html = Path(path).read_bytes().decode("utf-8", errors="replace")
            return self.convert_html_text(html, url=None, name=name)
        if suffix in LEGACY_OFFICE:
            with tempfile.TemporaryDirectory() as tmp:
                converted = self._libreoffice_convert(path, LEGACY_OFFICE[suffix], tmp)
                return self._convert(Path(converted), file_type)
        return self._convert(Path(path), file_type)

    def convert_markdown(self, markdown: str, name: str) -> ConversionResult:
        stream = DocumentStream(name=f"{Path(name).stem or 'document'}.md", stream=BytesIO(markdown.encode("utf-8")))
        return self._convert(stream, "md")

    def convert_html(self, html: str, name: str) -> ConversionResult:
        stream = DocumentStream(name=f"{Path(name).stem or 'page'}.html", stream=BytesIO(html.encode("utf-8")))
        return self._convert(stream, "html")

    def convert_html_text(self, html: str, url: Optional[str], name: str) -> ConversionResult:
        """Main content via trafilatura; full-HTML conversion when that finds too little."""
        markdown, title = extract_main_content(html, url=url)
        result = self.convert_markdown(markdown, name=name) if markdown else self.convert_html(html, name=name)
        if title:
            result.title = title
        return result

    # -------------------------------------------------------------- helpers
    def _convert(self, source, file_type: str) -> ConversionResult:
        started = time.perf_counter()
        kwargs = {}
        if settings.INGEST_MAX_PAGES:
            kwargs["page_range"] = (1, settings.INGEST_MAX_PAGES)
        with self._lock:  # Docling / EasyOCR are not safe to share across threads
            result = self.converter.convert(source, raises_on_error=True, **kwargs)
            doc = result.document
            ocr_images = 0
            if settings.OCR_IMAGES_IN_DOCS and (file_type in PICTURE_OCR_TYPES or file_type == "pdf"):
                ocr_images = self.picture_ocr.enrich_document(doc)
        seconds = time.perf_counter() - started
        status = getattr(result.status, "value", result.status)
        if str(status).lower() not in ("success", "conversionstatus.success"):
            logger.warning(f"Docling status for {getattr(source, 'name', source)}: {status} {result.errors or ''}")
        return ConversionResult(
            document=doc,
            title=document_title(doc),
            num_pages=doc.num_pages(),
            ocr_images=ocr_images,
            seconds=seconds,
        )

    @staticmethod
    def _libreoffice_convert(path: str, target_type: str, out_dir: str) -> str:
        soffice = soffice_path()
        if not soffice:
            raise RuntimeError("LibreOffice (soffice) is required to convert legacy Office formats")
        subprocess.run(
            [soffice, "--headless", "--convert-to", target_type, "--outdir", out_dir, path],
            check=True,
            capture_output=True,
            timeout=300,
        )
        converted = Path(out_dir) / f"{Path(path).stem}.{target_type}"
        if not converted.exists():
            raise RuntimeError(f"LibreOffice did not produce {converted.name}")
        return str(converted)
