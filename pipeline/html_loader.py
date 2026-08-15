"""Data Ingestion Layer - Format: HTML/Web Pages
Uses BeautifulSoup for cleaning + html2text to convert to Markdown"""

from typing import List, Dict, Any
import logging
import os
import requests

from bs4 import BeautifulSoup
import html2text

logger = logging.getLogger(__name__)


class HTMLPageLoader:
    """Load HTML pages from a file or URL, clean them, and convert to Markdown"""

    # Tags that don't contain valuable content
    TAGS_TO_REMOVE = ['script', 'style', 'nav', 'footer', 'header', 'meta', 'link', 'noscript']

    def __init__(self, timeout: int = 10):
        """
        Args:
            timeout: Request timeout in seconds
        """
        self.timeout = timeout
        self.h2t = html2text.HTML2Text()
        self.h2t.ignore_links = False
        self.h2t.ignore_images = False
        self.h2t.ignore_emphasis = False

    def load_from_url(self, url: str) -> List[Dict[str, Any]]:
        """Load HTML from a URL"""
        documents = []

        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.encoding = 'utf-8'

            # Fail fast on HTTP errors (e.g. 404/500) instead of parsing an
            # error page as if it were real content
            response.raise_for_status()

            html_content = response.text
            markdown_content, title = self._clean_and_convert_html(html_content)

            if markdown_content.strip():
                documents.append({
                    'content': markdown_content,
                    'source': url,
                    'metadata': {
                        'file_type': 'html',
                        'source': url,  # no real 'page' concept for HTML/web content
                        'source_type': 'url',
                        'url': url,
                        'title': title,
                        'status_code': response.status_code
                    }
                })

            logger.info(f"Successfully loaded URL {url}")

        except requests.RequestException as e:
            logger.error(f"Error fetching URL {url}: {e}")
        except Exception as e:
            logger.error(f"Error processing URL {url}: {e}")

        return documents

    def load_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Load HTML from a local file"""
        documents = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()

            markdown_content, title = self._clean_and_convert_html(html_content)

            if markdown_content.strip():
                documents.append({
                    'content': markdown_content,
                    'source': file_path,
                    'metadata': {
                        'file_type': 'html',
                        'source': os.path.basename(file_path),
                        'source_type': 'file',
                        'title': title
                    }
                })

            logger.info(f"Successfully loaded HTML file {file_path}")

        except Exception as e:
            logger.error(f"Error loading HTML file {file_path}: {e}")

        return documents

    def _clean_and_convert_html(self, html_content: str) -> tuple[str, str]:
        """Clean HTML and convert it to Markdown"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')

            # Extract title before removing elements
            title = ''
            if soup.title:
                title = soup.title.string or 'Untitled'

            # Remove unwanted tags
            for tag_name in self.TAGS_TO_REMOVE:
                for tag in soup.find_all(tag_name):
                    tag.decompose()

            # Remove empty tags
            self._remove_empty_tags(soup)

            # Convert to Markdown
            markdown_content = self.h2t.handle(str(soup))

            # Clean up excessive whitespace
            markdown_content = self._clean_markdown(markdown_content)

            return markdown_content, title

        except Exception as e:
            logger.error(f"Error cleaning HTML: {e}")
            return "", ""

    def _remove_empty_tags(self, soup: BeautifulSoup) -> None:
        """Remove empty tags, repeating until no more can be removed.

        A single pass isn't enough: removing an empty child can leave its
        parent empty too (e.g. <div><span></span></div> -> after removing
        <span>, <div> becomes empty and must be removed on the next pass).
        """
        while True:
            removed_any = False
            for tag in soup.find_all():
                is_empty = (
                    len(tag.contents) == 0
                    or (len(tag.contents) == 1 and isinstance(tag.contents[0], str) and not tag.get_text(strip=True))
                )
                if is_empty and tag.name not in ['br', 'hr', 'img', 'input', 'meta', 'link']:
                    tag.decompose()
                    removed_any = True
            if not removed_any:
                break

    def _clean_markdown(self, text: str) -> str:
        """Clean up Markdown text"""
        lines = text.split('\n')
        cleaned_lines = []
        empty_count = 0

        for line in lines:
            stripped = line.strip()

            # Skip excessive empty lines
            if not stripped:
                empty_count += 1
                if empty_count <= 2:  # Allow at most 2 consecutive empty lines
                    cleaned_lines.append(line)
            else:
                empty_count = 0
                cleaned_lines.append(line)

        return '\n'.join(cleaned_lines)
