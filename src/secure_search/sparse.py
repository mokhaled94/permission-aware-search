"""BM25 as sparse vectors. Qdrant supplies the IDF part at query time."""

import re
import zlib
from collections import Counter

from qdrant_client.models import SparseVector

K1, B, AVERAGE_LENGTH = 1.2, 0.75, 250


def _terms(text: str) -> Counter:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return Counter(zlib.crc32(w.encode()) for w in words)


def document_vector(text: str) -> SparseVector:
    terms = _terms(text)
    norm = K1 * (1 - B + B * terms.total() / AVERAGE_LENGTH)
    weights = [n * (K1 + 1) / (n + norm) for n in terms.values()]
    return SparseVector(indices=list(terms), values=weights)


def query_vector(text: str) -> SparseVector:
    terms = _terms(text)
    return SparseVector(indices=list(terms), values=[1.0] * len(terms))
