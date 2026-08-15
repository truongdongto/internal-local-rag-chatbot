"""Data Ingestion Layer - Format: Word Documents
Uses Unstructured to parse .docx files and convert them to Markdown"""

from typing import List, Dict, Any, Optional
import logging
import os
from pathlib import Path

USE_UNSTRUCTURED = True
try:
    from unstructured.partition.docx import partition_docx
except Exception:
    USE_UNSTRUCTURED = False
    try:
        from docx import Document
    except Exception:
        Document = None

logger = logging.getLogger(__name__)


class WordDocumentLoader:
    """Load Word documents (.docx) and convert them to Markdown format"""

    def load(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract structured content from a DOCX file"""
        documents = []

        try:
            if USE_UNSTRUCTURED:
                # Partition the DOCX file - returns a list of Element objects
                elements = partition_docx(file_path)
                if not elements:
                    logger.warning(f"No content found in {file_path}")
                    return documents
                # Group elements into logical chunks
                chunks = self._group_elements(elements)
                # Convert each chunk into markdown format
                for chunk_idx, chunk in enumerate(chunks):
                    markdown_content = self._elements_to_markdown(chunk)
                    if markdown_content.strip():
                        page_number = self._first_page_number(chunk)
                        metadata = {
                            'file_type': 'docx',
                            'source': os.path.basename(file_path),
                            'chunk_number': chunk_idx + 1,
                            'element_count': len(chunk)
                        }
                        # DOCX is reflowable and usually has no reliable page info; only
                        # set 'page' when unstructured actually reports one for an element
                        if page_number is not None:
                            metadata['page'] = page_number
                        documents.append({
                            'content': markdown_content,
                            'source': file_path,
                            'chunk_index': chunk_idx,
                            'metadata': metadata
                        })
                logger.info(f"Successfully loaded DOCX {file_path} - {len(documents)} chunks created (unstructured)")
            else:
                # Fallback: use python-docx to extract paragraphs
                if Document is None:
                    logger.error("Neither unstructured nor python-docx available to parse DOCX files")
                    return documents
                doc = Document(file_path)
                paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
                if not paragraphs:
                    logger.warning(f"No text paragraphs found in {file_path}")
                    return documents
                # Simple chunking by paragraph groups
                chunk = []
                for idx, para in enumerate(paragraphs):
                    chunk.append(para)
                    # Create a chunk every ~20 paragraphs
                    if len(chunk) >= 20:
                        markdown_content = "\n\n".join(chunk)
                        documents.append({
                            'content': markdown_content,
                            'source': file_path,
                            'chunk_index': len(documents),
                            'metadata': {
                                'file_type': 'docx',
                                'source': os.path.basename(file_path),
                                'chunk_number': len(documents) + 1,
                                'element_count': len(chunk)
                                # No real 'page' available via python-docx (docx is
                                # reflowable); citations fall back to chunk_number.
                            }
                        })
                        chunk = []
                if chunk:
                    markdown_content = "\n\n".join(chunk)
                    documents.append({
                        'content': markdown_content,
                        'source': file_path,
                        'chunk_index': len(documents),
                        'metadata': {
                            'file_type': 'docx',
                            'source': os.path.basename(file_path),
                            'chunk_number': len(documents) + 1,
                            'element_count': len(chunk)
                        }
                    })
                logger.info(f"Successfully loaded DOCX {file_path} - {len(documents)} chunks created (python-docx)")
        except Exception as e:
            logger.error(f"Error loading DOCX {file_path}: {e}")

        return documents

    def _first_page_number(self, elements: List[Any]) -> Optional[int]:
        """
        Best-effort extraction of a real page number from unstructured elements.
        DOCX is a reflowable format, so unstructured usually can't report page
        numbers, but returns them if the underlying parser managed to detect
        page breaks. Returns None when no element in the chunk has one.
        """
        for element in elements:
            page_number = getattr(getattr(element, 'metadata', None), 'page_number', None)
            if page_number is not None:
                return page_number
        return None

    def _group_elements(self, elements: List[Any], max_chunk_size: int = 3000) -> List[List[Any]]:
        """Group elements into chunks based on size"""
        chunks = []
        current_chunk = []
        current_size = 0

        for element in elements:
            element_text = str(element)
            element_size = len(element_text)

            # If adding this element would exceed the max size, start a new chunk
            if current_size + element_size > max_chunk_size and current_chunk:
                chunks.append(current_chunk)
                current_chunk = []
                current_size = 0

            current_chunk.append(element)
            current_size += element_size

        # Add the final chunk
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _elements_to_markdown(self, elements: List[Any]) -> str:
        """Convert Unstructured elements into Markdown format"""
        markdown_lines = []

        for element in elements:
            element_type = type(element).__name__
            element_text = str(element)

            # Map element types to markdown
            if element_type == "Title":
                markdown_lines.append(f"# {element_text}\n")
            elif element_type == "Heading":
                markdown_lines.append(f"## {element_text}\n")
            elif element_type in ["NarrativeText", "Text"]:
                markdown_lines.append(f"{element_text}\n")
            elif element_type == "ListItem":
                markdown_lines.append(f"- {element_text}\n")
            elif element_type == "Table":
                markdown_lines.append(f"{element_text}\n")
            else:
                markdown_lines.append(f"{element_text}\n")

        return "".join(markdown_lines)
