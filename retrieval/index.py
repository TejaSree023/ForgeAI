from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass
class Chunk:
    chunk_id: str
    document: str
    text: str


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and less than chunk_size")
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunks.append(normalized[start:end])
        if end == len(normalized):
            break
        start = end - overlap
    return chunks


class VectorIndex:
    """Small dependency-light lexical fallback with reusable API."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def index_documents(
        self,
        documents: Iterable[dict[str, str]],
        chunk_size: int = 800,
        overlap: int = 100,
    ) -> None:
        self.chunks = []
        for document in documents:
            for position, text in enumerate(
                chunk_text(document["text"], chunk_size, overlap)
            ):
                digest = hashlib.sha256(
                    f'{document["filename"]}:{position}:{text}'.encode()
                ).hexdigest()[:12]
                self.chunks.append(
                    Chunk(digest, document["filename"], text)
                )

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, str]]:
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        ranked = []
        for chunk in self.chunks:
            chunk_terms = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            overlap = len(query_terms & chunk_terms)
            score = overlap / max(1, len(query_terms))
            if overlap:
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            {"document": chunk.document, "text": chunk.text, "score": str(score)}
            for score, chunk in ranked[:top_k]
        ]
