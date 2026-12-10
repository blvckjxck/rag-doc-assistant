"""FastAPI application exposing the RAG service endpoints."""

import json
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.llm_client import OllamaLLMClient
from app.rag_service import RAGService
from app.schemas import AskRequest, AskResponse, UploadResponse

logger = logging.getLogger("rag")


class JsonLogFormatter(logging.Formatter):
    """Logging formatter that renders log records as JSON lines."""

    _RESERVED_KEYS = frozenset(
        {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key in self._RESERVED_KEYS or key.startswith("_"):
                continue
            log_entry[key] = value
        return json.dumps(log_entry)


def configure_logging() -> None:
    """Install the JSON structured logging handler."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logging.basicConfig(
        level=settings.LOG_LEVEL,
        handlers=[handler],
        force=True,
    )


configure_logging()

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
STATIC_INDEX: Path = STATIC_DIR / "index.html"

_rag_service: RAGService | None = None
_llm_client: OllamaLLMClient | None = None


def get_rag_service() -> RAGService:
    """Return the process-wide RAG service, creating it lazily."""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(index_path=settings.FAISS_INDEX_PATH)
    return _rag_service


def get_llm_client() -> OllamaLLMClient:
    """Return the process-wide Ollama LLM client, creating it lazily."""
    global _llm_client
    if _llm_client is None:
        _llm_client = OllamaLLMClient()
    return _llm_client


app = FastAPI(
    title="RAG Doc Assistant",
    description=(
        "Asynchronous RAG service that answers questions over uploaded PDF documents "
        "using a local Ollama model."
    ),
    version="1.0.0",
)


@app.get("/", response_class=FileResponse)
async def read_root() -> FileResponse:
    """Serve the web UI."""
    return FileResponse(path=str(STATIC_INDEX), media_type="text/html")


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    rag_service: RAGService = Depends(get_rag_service),
) -> UploadResponse:
    """Ingest an uploaded PDF document into the RAG index."""
    content = await file.read()
    filename = file.filename or "uploaded.pdf"
    chunks_added = await rag_service.add_document(filename=filename, content=content)
    logger.info(
        "document_uploaded filename=%s chunks_added=%d",
        filename,
        chunks_added,
    )
    return UploadResponse(filename=filename, chunks_added=chunks_added)


@app.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
    llm_client: OllamaLLMClient = Depends(get_llm_client),
) -> AskResponse:
    """Answer a question using the uploaded documents."""
    started_search = time.perf_counter()
    chunks = await rag_service.search(payload.question)
    search_time_seconds = time.perf_counter() - started_search
    context = rag_service.build_context(chunks)
    logger.info(
        "search_completed",
        extra={
            "question": payload.question,
            "search_time_seconds": search_time_seconds,
            "chunks_found": len(chunks),
        },
    )
    started_generation = time.perf_counter()
    answer = await llm_client.generate_answer(payload.question, context)
    generation_time_seconds = time.perf_counter() - started_generation
    sources: list[dict[str, Any]] = [
        {"filename": chunk.filename, "page": chunk.page} for chunk in chunks
    ]
    logger.info(
        "answer_generated",
        extra={
            "question": payload.question,
            "generation_time_seconds": generation_time_seconds,
            "answer_length": len(answer),
        },
    )
    return AskResponse(answer=answer, sources=sources)
