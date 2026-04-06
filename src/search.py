"""
search.py — Keyword + semantic search over extracted documents.

This module provides two search modes:
1. Keyword search (regex-based, like the original notebook's H2S search)
2. Semantic search (FAISS + sentence-transformers embeddings)

Maps to resume bullet: "Built a RAG layer on top of the structured data
(OpenAI embeddings + FAISS + FastAPI) so users can ask natural language
questions over the processed documents."

The semantic search uses free, local sentence-transformers instead of
OpenAI embeddings, so it costs nothing to run.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result."""
    document: str       # Source PDF name
    page_number: int
    text_snippet: str   # Relevant text chunk
    score: float        # Similarity score (0-1 for semantic, 1.0 for keyword match)
    match_type: str     # "keyword" or "semantic"


class DocumentSearchEngine:
    """
    Combined keyword + semantic search over processed documents.

    Usage:
        engine = DocumentSearchEngine()
        engine.index_documents(results_dir)
        results = engine.search("H2S concentration levels")
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.embedding_model_name = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._model = None
        self._index = None
        self._chunks: list[dict] = []  # Metadata for each indexed chunk

    def _load_model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.embedding_model_name)
            logger.info(f"Loaded embedding model: {self.embedding_model_name}")

    def index_documents(self, results_dir: str | Path):
        """
        Build a FAISS index from processed JSON results.

        Args:
            results_dir: Directory containing JSON output files from the pipeline.
        """
        import faiss

        self._load_model()

        results_dir = Path(results_dir)
        all_chunks = []

        for json_file in results_dir.glob("*.json"):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            for page in data.get("pages", []):
                text = page.get("text", "")
                if not text.strip():
                    continue

                # Split into chunks
                chunks = self._chunk_text(text)
                for chunk in chunks:
                    all_chunks.append({
                        "text": chunk,
                        "document": data.get("source", json_file.stem),
                        "page_number": page.get("page_number", 0),
                    })

        if not all_chunks:
            logger.warning("No documents to index")
            return

        # Generate embeddings
        texts = [c["text"] for c in all_chunks]
        embeddings = self._model.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Build FAISS index
        dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dimension)  # Inner product = cosine after normalization
        self._index.add(embeddings)
        self._chunks = all_chunks

        logger.info(f"Indexed {len(all_chunks)} chunks from {len(list(results_dir.glob('*.json')))} documents")

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        """
        Search across indexed documents.

        Args:
            query: Search query (natural language or keyword).
            top_k: Number of results to return.
            mode: "keyword", "semantic", or "hybrid" (both).

        Returns:
            List of SearchResult objects, sorted by relevance.
        """
        results = []

        if mode in ("keyword", "hybrid"):
            results.extend(self._keyword_search(query, top_k))

        if mode in ("semantic", "hybrid") and self._index is not None:
            results.extend(self._semantic_search(query, top_k))

        # Deduplicate and sort by score
        seen = set()
        unique_results = []
        for r in sorted(results, key=lambda x: x.score, reverse=True):
            key = (r.document, r.page_number, r.text_snippet[:100])
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        return unique_results[:top_k]

    def _keyword_search(self, query: str, top_k: int) -> list[SearchResult]:
        """Regex-based keyword search (like the original notebook's H2S search)."""
        pattern = re.compile(r"\b" + re.escape(query) + r"\b", re.IGNORECASE)
        results = []

        for chunk in self._chunks:
            if pattern.search(chunk["text"]):
                # Extract snippet around the match
                match = pattern.search(chunk["text"])
                start = max(0, match.start() - 100)
                end = min(len(chunk["text"]), match.end() + 100)
                snippet = "..." + chunk["text"][start:end] + "..."

                results.append(SearchResult(
                    document=chunk["document"],
                    page_number=chunk["page_number"],
                    text_snippet=snippet,
                    score=1.0,
                    match_type="keyword",
                ))

        return results[:top_k]

    def _semantic_search(self, query: str, top_k: int) -> list[SearchResult]:
        """FAISS-based semantic search."""
        import faiss

        self._load_model()

        query_embedding = self._model.encode([query])
        query_embedding = np.array(query_embedding, dtype=np.float32)
        faiss.normalize_L2(query_embedding)

        scores, indices = self._index.search(query_embedding, top_k)
        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            results.append(SearchResult(
                document=chunk["document"],
                page_number=chunk["page_number"],
                text_snippet=chunk["text"][:300] + "...",
                score=float(score),
                match_type="semantic",
            ))

        return results

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks for indexing."""
        words = text.split()
        chunks = []

        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk = " ".join(words[i : i + self.chunk_size])
            if chunk.strip():
                chunks.append(chunk)

        return chunks if chunks else [text]

    def save_index(self, path: str | Path):
        """Save FAISS index and metadata to disk."""
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(path / "index.faiss"))

        with open(path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved index to {path}")

    def load_index(self, path: str | Path):
        """Load FAISS index and metadata from disk."""
        import faiss

        path = Path(path)

        self._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "chunks.json", "r", encoding="utf-8") as f:
            self._chunks = json.load(f)

        logger.info(f"Loaded index from {path}: {len(self._chunks)} chunks")
