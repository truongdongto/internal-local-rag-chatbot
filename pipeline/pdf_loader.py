"""Data Ingestion Layer - Format: PDF (Text-based)
Uses PyMuPDF (fitz) for text-based PDFs"""

from typing import List, Dict, Any
import fitz
import logging
import os

logger = logging.getLogger(__name__)


class PDFTextLoader:
    """Load text-based PDFs - scanned PDFs are skipped"""

    def __init__(self, min_text_ratio: float = 0.1):
        """
        Args:
            min_text_ratio: Minimum text ratio to consider a PDF text-based (0.0-1.0)
        """
        self.min_text_ratio = min_text_ratio

    def _is_text_based(self, doc: fitz.Document, sample_pages: int = 3) -> bool:
        """Check whether a PDF is text-based"""
        total_text_length = 0
        total_pages = min(sample_pages, len(doc))

        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text()
            total_text_length += len(text)

        avg_text_length = total_text_length / total_pages if total_pages > 0 else 0
        is_text_based = avg_text_length > 50

        if not is_text_based:
            logger.warning(f"PDF appears to be scanned, not text-based")

        return is_text_based

    def load(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract text from a text-based PDF"""
        documents = []
        doc = None

        try:
            doc = fitz.open(file_path)

            # Check if text-based
            if not self._is_text_based(doc):
                logger.warning(f"Skipping scanned PDF: {file_path}")
                return documents

            # Extract text from each page
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()

                if text.strip():
                    # Extract metadata from the PDF
                    metadata = doc.metadata or {}

                    documents.append({
                        'content': text,
                        'source': file_path,
                        'page': page_num + 1,
                        'metadata': {
                            'file_type': 'pdf',
                            'source': os.path.basename(file_path),
                            'page': page_num + 1,
                            'page_number': page_num + 1,  # kept for backward compatibility
                            'total_pages': len(doc),
                        }
                    })

            logger.info(f"Successfully loaded PDF {file_path} - {len(documents)} pages extracted")

        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
        finally:
            if doc is not None:
                doc.close()

        return documents
