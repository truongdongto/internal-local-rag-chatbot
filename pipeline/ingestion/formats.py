"""Supported input formats and file-type detection."""

from pathlib import Path
from typing import Dict, List, Optional
import os
import shutil

# extension -> logical file type
EXTENSION_TYPES: Dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".dotx": "docx",
    ".docm": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".csv": "csv",
    ".html": "html",
    ".htm": "html",
    ".xhtml": "html",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tif": "image",
    ".tiff": "image",
    ".bmp": "image",
    ".webp": "image",
}

# Legacy / OpenDocument formats, converted with LibreOffice (if installed)
LEGACY_OFFICE: Dict[str, str] = {
    ".doc": "docx",
    ".odt": "docx",
    ".rtf": "docx",
    ".ppt": "pptx",
    ".odp": "pptx",
    ".xls": "xlsx",
    ".ods": "xlsx",
}

# MIME types (from HTTP responses) that should be downloaded and converted as files
MIME_EXTENSIONS: Dict[str, str] = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "text/csv": ".csv",
    "text/markdown": ".md",
    "text/plain": ".txt",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/tiff": ".tiff",
    "image/webp": ".webp",
}

# Formats whose embedded pictures are OCR'd separately (PDF/images are OCR'd by Docling itself)
PICTURE_OCR_TYPES = {"docx", "pptx", "xlsx"}


def soffice_path() -> Optional[str]:
    candidates = [shutil.which("soffice"), "/Applications/LibreOffice.app/Contents/MacOS/soffice"]
    return next((c for c in candidates if c and os.path.exists(c)), None)


def supported_extensions() -> List[str]:
    exts = list(EXTENSION_TYPES)
    if soffice_path():
        exts += list(LEGACY_OFFICE)
    return sorted(exts)


def detect_file_type(path: str) -> Optional[str]:
    ext = Path(path).suffix.lower()
    if ext in EXTENSION_TYPES:
        return EXTENSION_TYPES[ext]
    if ext in LEGACY_OFFICE and soffice_path():
        return LEGACY_OFFICE[ext]
    return None


def is_supported(path: str) -> bool:
    return detect_file_type(path) is not None
