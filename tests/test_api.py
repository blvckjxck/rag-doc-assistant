"""Integration tests for the RAG service API endpoints."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest_asyncio
from httpx import ASGITransport, MockTransport

from app.llm_client import OllamaLLMClient
from app.main import app, get_llm_client, get_rag_service
from app.rag_service import RAGService

EMBEDDING_VECTOR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
ANSWER = "The answer is 42."


def _build_pdf(text: str) -> bytes:
    """Create a minimal single-page PDF document containing the given text."""
    content_stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        4: (
            b"<< /Length "
            + str(len(content_stream) + 1).encode("ascii")
            + b" >>\nstream\n"
            + content_stream
            + b"\nendstream"
        ),
        5: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    pdf = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(pdf)
        pdf += f"{number} 0 obj\n".encode("ascii")
        pdf += objects[number]
        pdf += b"\nendobj\n"
    xref_position = len(pdf)
    max_object = max(objects)
    pdf += f"xref\n0 {max_object + 1}\n".encode("ascii")
    pdf += b"0000000000 65535 f \n"
    for number in range(1, max_object + 1):
        pdf += f"{offsets[number]:010d} 00000 n \n".encode("ascii")
    pdf += (
        f"trailer\n<< /Size {max_object + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def _embed_handler(request: httpx.Request) -> httpx.Response:
    """Mock the Ollama ``/api/embed`` endpoint."""
    payload = json.loads(request.content)
    texts: list[str] = payload.get("input") or []
    embeddings = [list(EMBEDDING_VECTOR) for _ in texts]
    return httpx.Response(200, json={"embeddings": embeddings})


def _chat_handler(request: httpx.Request) -> httpx.Response:
    """Mock the Ollama ``/api/chat`` endpoint."""
    return httpx.Response(200, json={"message": {"role": "assistant", "content": ANSWER}})


@pytest_asyncio.fixture
async def client(tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    """Provide an ``httpx.AsyncClient`` wired to the FastAPI app with mocked Ollama."""
    rag_service = RAGService(
        index_path=str(tmp_path / "faiss_index"),
        client=httpx.AsyncClient(
            transport=MockTransport(_embed_handler),
            base_url="http://ollama",
        ),
    )
    llm_client = OllamaLLMClient(
        transport=MockTransport(_chat_handler),
        base_url="http://ollama",
        model="mock-model",
    )
    app.dependency_overrides[get_rag_service] = lambda: rag_service
    app.dependency_overrides[get_llm_client] = lambda: llm_client
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as http_client:
        yield http_client
    app.dependency_overrides.clear()


async def test_health(client: httpx.AsyncClient) -> None:
    """Health endpoint should return a simple OK payload."""
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_upload_returns_chunk_count(client: httpx.AsyncClient) -> None:
    """Upload endpoint should parse the PDF and report the added chunk count."""
    pdf_bytes = _build_pdf("Hello world. This is a test document about RAG.")
    response = await client.post(
        "/upload",
        files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "test.pdf"
    assert body["chunks_added"] == 1


async def test_ask_returns_answer_and_sources(client: httpx.AsyncClient) -> None:
    """Ask endpoint should return the LLM answer and the source metadata."""
    pdf_bytes = _build_pdf("Hello world. This is a test document about RAG.")
    upload_response = await client.post(
        "/upload",
        files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_response.status_code == 200

    response = await client.post("/ask", json={"question": "What is the answer?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ANSWER
    assert body["sources"] == [{"filename": "test.pdf", "page": 1}]
