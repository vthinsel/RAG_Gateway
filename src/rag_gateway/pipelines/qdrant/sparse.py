import re
import unicodedata
import zlib
from collections import Counter

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase, accent-folded word tokens, suitable for French and English text."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(character for character in normalized if not unicodedata.combining(character))
    return [token for token in _TOKEN.findall(folded) if len(token) > 1 or token.isdigit()]


def _index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


class Bm25SparseEncoder:
    """Client-side BM25 term weights for Qdrant sparse vectors.

    Documents carry the BM25 term-frequency component; Qdrant applies IDF at query
    time through the sparse vector ``idf`` modifier, so no corpus statistics are
    kept by the gateway. Token indices are stable 31-bit CRC32 hashes.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, average_length: float = 256.0) -> None:
        self.k1 = k1
        self.b = b
        self.average_length = average_length

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        tokens = tokenize(text)
        if not tokens:
            return [], []
        length_norm = 1 - self.b + self.b * len(tokens) / self.average_length
        weights: dict[int, float] = {}
        for token, frequency in Counter(tokens).items():
            weight = frequency * (self.k1 + 1) / (frequency + self.k1 * length_norm)
            index = _index(token)
            weights[index] = weights.get(index, 0.0) + weight
        indices = sorted(weights)
        return indices, [weights[index] for index in indices]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        indices = sorted({_index(token) for token in tokenize(text)})
        return indices, [1.0] * len(indices)
