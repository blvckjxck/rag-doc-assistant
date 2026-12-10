"""Retrieval service for the RAG pipeline.

Extracts text from uploaded PDFs, splits it into overlapping chunks, embeds
the chunks through the Ollama ``/api/embed`` endpoint and stores the vectors
in a FAISS index that is persisted to disk.

All CPU-bound work (PDF parsing, FAISS indexing) is offloaded from the event
loop via :func:`asyncio.to_thread`.
"""

import asyncio
import io
import json
import logging
import os
from typing import Any

import faiss
import httpx
import numpy as np
import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)


class DocumentChunk(BaseModel):
    """A text chunk paired with the metadata of its origin."""

    text: str
    filename: str
    page: int


class RAGService:
    """FAISS index with Ollama embeddings used for document retrieval."""

    def __init__(
        self,
        *,
        index_path: str = settings.FAISS_INDEX_PATH,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        top_k: int = settings.TOP_K,
        timeout: float = settings.OLLAMA_TIMEOUT,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
        self._index_path = index_path
        self._top_k = top_k
        self._timeout = timeout
        self._client = client
        self._index: faiss.Index | None = None
        self._chunks: list[DocumentChunk] = []
        self._load_state()

    # region Persistence

    def _load_state(self) -> None:
        """Restore the FAISS index and chunk metadata from disk."""
        if not os.path.isfile(self._index_path):
            return
        self._index = faiss.read_index(self._index_path)
        sidecar_path = f"{self._index_path}.json"
        if not os.path.isfile(sidecar_path):
            return
        with open(sidecar_path, encoding="utf-8") as sidecar_file:
            raw_chunks = json.load(sidecar_file)
        if not isinstance(raw_chunks, list):
            return
        chunks: list[DocumentChunk] = []
        for chunk in raw_chunks:
            if not isinstance(chunk, dict):
                continue
            chunks.append(
                DocumentChunk(
                    text=str(chunk.get("text") or ""),
                    filename=str(chunk.get("filename") or ""),
                    page=int(chunk.get("page") or 0),
                )
            )
        self._chunks = chunks

    def _save_index(self, index: faiss.Index) -> None:
        """Write the FAISS index binary to disk."""
        directory = os.path.dirname(self._index_path) or "."
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(index, self._index_path)

    def _save_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Persist chunk metadata next to the FAISS index file."""
        directory = os.path.dirname(self._index_path) or "."
        os.makedirs(directory, exist_ok=True)
        payload: list[dict[str, Any]] = [
            {"filename": chunk.filename, "page": chunk.page, "text": chunk.text}
            for chunk in chunks
        ]
        sidecar_path = f"{self._index_path}.json"
        with open(sidecar_path, "w", encoding="utf-8") as sidecar_file:
            json.dump(payload, sidecar_file)

    # endregion

    # region Public API

    async def add_document(self, filename: str, content: bytes) -> int:
        """Ingest a PDF document and add its chunks to the index.

        Returns the number of chunks that were added.
        """
        clean_name = os.path.basename(filename) or "document.pdf"
        page_texts = await asyncio.to_thread(self._extract_page_texts, clean_name, content)
        chunks: list[DocumentChunk] = []
        for text, page_number in page_texts:
            if not text.strip():
                continue
            pieces = self._splitter.split_text(text)
            for piece in pieces:
                if not piece.strip():
                    continue
                chunks.append(
                    DocumentChunk(text=piece, filename=clean_name, page=page_number)
                )
        if not chunks:
            logger.warning("no_text_extracted filename=%s", clean_name)
            return 0
        embeddings = await self._embed([chunk.text for chunk in chunks])
        vectors = np.asarray(embeddings, dtype=np.float32)
        index = (
            self._index
            if self._index is not None
            else faiss.IndexFlatL2(int(vectors.shape[1]))
        )
        await asyncio.to_thread(index.add, vectors)
        self._index = index
        self._chunks.extend(chunks)
        await asyncio.to_thread(self._save_index, index)
        await asyncio.to_thread(self._save_chunks, self._chunks)
        return len(chunks)

    async def search(self, question: str) -> list[DocumentChunk]:
        """Embed the question and return the most similar chunks."""
        index = self._index
        if index is None or index.ntotal == 0 or not self._chunks:
            return []
        embedding = await self._embed([question])
        vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        top_k = min(self._top_k, len(self._chunks))
        distances, rows = await asyncio.to_thread(index.search, vector, top_k)
        hits: list[DocumentChunk] = []
        for row in rows[0].tolist():
            if row == -1:
                continue
            hits.append(self._chunks[int(row)])
        return hits

    def build_context(self, chunks: list[DocumentChunk]) -> str:
        """Build the retrieval context string for the LLM prompt."""
        parts: list[str] = []
        for chunk in chunks:
            parts.append(f"Source: {chunk.filename} (page {chunk.page})\n{chunk.text}")
        return "\n\n".join(parts)

    # endregion

    # region Internals

    def _make_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        return httpx.AsyncClient(
            base_url=settings.OLLAMA_BASE_URL,
            timeout=self._timeout,
        )

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        """Request embeddings for the given texts from Ollama."""
        owns_client = self._client is None
        client = self._make_client()
        try:
            response = await client.post(
                f"{settings.OLLAMA_BASE_URL}/api/embed",
                json={"model": settings.EMBEDDING_MODEL, "input": texts},
            )
            response.raise_for_status()
            payload = response.json()
            raw_embeddings = payload.get("embeddings")
            if not isinstance(raw_embeddings, list) or not raw_embeddings:
                raise RuntimeError(
                    f"Ollama did not return embeddings for model {settings.EMBEDDING_MODEL}"
                )
            embeddings: list[list[float]] = [
                [float(value) for value in vector] for vector in raw_embeddings
            ]
        finally:
            if owns_client:
                await client.aclose()
        return embeddings

    def _extract_page_texts(
        self, filename: str, content: bytes
    ) -> list[tuple[str, int]]:
        """Extract text per PDF page with 1-based page numbers."""
        reader = pypdf.PdfReader(io.BytesIO(content))
        page_texts: list[tuple[str, int]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            page_texts.append((text, page_number))
        return page_texts

    # endregion
