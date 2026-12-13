"""BM25 sparse vectors for Qdrant hybrid search.

The client computes the term-frequency part of BM25; Qdrant applies IDF on the
server (``Modifier.IDF`` on the sparse vector), so the index never has to be
rebuilt when documents are added or removed.

Tokenisation is Vietnamese-aware:
- Unicode NFC normalisation + lower-casing, diacritics are kept
  ("má", "mà", "mã" are different words in Vietnamese);
- Vietnamese words are made of space-separated syllables, so adjacent syllable
  bigrams ("nghỉ_phép", "hợp_đồng") are indexed as well to reward phrase matches.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List
import re
import unicodedata

import mmh3

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset(
    """
    a an and are as at be been but by for from has have in is it its of on or that the this
    to was were will with which who what when where how do does did not no can could would
    should may might than then there their them they these those such into about over also
    và là của các một những cho trong về có này đó với được không khi từ để như tại thì mà
    nên vì nếu sẽ đã đang bị cũng rằng hay hoặc nhưng theo ra vào lại thế nào gì ai đâu bao
    nhiêu sao vậy thì ở trên dưới nữa rồi chỉ còn mới đều
    """.split()
)


@dataclass
class SparseVectorData:
    indices: List[int]
    values: List[float]

    def is_empty(self) -> bool:
        return not self.indices


class BM25SparseEncoder:
    """Encode documents and queries into BM25 sparse vectors."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_doc_len: float = 150.0, use_bigrams: bool = True):
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len
        self.use_bigrams = use_bigrams

    @staticmethod
    def _normalise(text: str) -> str:
        return unicodedata.normalize("NFC", text or "").lower()

    def tokenize(self, text: str) -> List[str]:
        """Return unigram (+ bigram) terms, stopwords removed."""
        words = [w.strip("_") for w in _TOKEN_RE.findall(self._normalise(text))]
        words = [w for w in words if w]
        terms = [w for w in words if w not in STOPWORDS]
        if self.use_bigrams:
            for left, right in zip(words, words[1:]):
                if left not in STOPWORDS and right not in STOPWORDS:
                    terms.append(f"{left}_{right}")
        return terms

    @staticmethod
    def _term_index(term: str) -> int:
        return mmh3.hash(term, signed=False)

    def encode_document(self, text: str) -> SparseVectorData:
        terms = self.tokenize(text)
        if not terms:
            return SparseVectorData([], [])
        doc_len = len(terms)
        norm = self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
        weights: Dict[int, float] = {}
        for term, tf in Counter(terms).items():
            idx = self._term_index(term)
            weights[idx] = weights.get(idx, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return SparseVectorData(list(weights.keys()), list(weights.values()))

    def encode_documents(self, texts: List[str]) -> List[SparseVectorData]:
        return [self.encode_document(t) for t in texts]

    def encode_query(self, text: str) -> SparseVectorData:
        indices = list(dict.fromkeys(self._term_index(t) for t in self.tokenize(text)))
        return SparseVectorData(indices, [1.0] * len(indices))
