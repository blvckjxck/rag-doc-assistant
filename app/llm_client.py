"""Async LLM client for the Ollama ``/api/chat`` endpoint."""

import logging
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a strict retrieval-augmented assistant. "
    "Answer the user question using ONLY the provided context. "
    "Do not use outside knowledge and never invent facts. "
    "If the answer is not present in the context, respond honestly that you could "
    "not find it in the provided documents. "
    "Keep the answer concise and based solely on the provided context."
)


class OllamaLLMClient:
    """Async client for generating answers via Ollama chat API."""

    def __init__(
        self,
        *,
        base_url: str = settings.OLLAMA_BASE_URL,
        model: str = settings.LLM_MODEL,
        timeout: float = settings.OLLAMA_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url
        self._model = model
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        """Create an HTTP client for the Ollama API."""
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        )

    async def generate_answer(self, question: str, context: str) -> str:
        """Generate an answer grounded in the provided context."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        async with self._client() as client:
            response = await client.post(
                f"{self._base_url}/api/chat",
                json={"model": self._model, "messages": messages, "stream": False},
            )
            response.raise_for_status()
            payload = response.json()
            message = payload.get("message") or {}
            answer = message.get("content") or ""
            if not answer:
                raise RuntimeError(
                    f"Ollama returned an empty answer for model {self._model}"
                )
            return str(answer)
