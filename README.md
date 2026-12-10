# RAG Doc Assistant

An asynchronous **RAG (Retrieval-Augmented Generation)** service built with
**FastAPI** that answers questions over uploaded **PDF documents** using a
**local [Ollama](https://ollama.com)** installation.

Upload a PDF, ask a question in natural language, and get an answer grounded
in your documents — together with the exact sources (file name and page
number) the answer was derived from. The LLM is instructed via a strict
system prompt to answer **only** from the retrieved context and to honestly
say so when the answer is not present in the documents, instead of
hallucinating facts.

## Features

- **Async end-to-end** — FastAPI + `httpx.AsyncClient`; heavy CPU work (PDF
  parsing, FAISS operations) is offloaded from the event loop via
  `asyncio.to_thread`.
- **Persistent vector store** — FAISS index plus chunk metadata are saved to
  disk (`data/faiss_index` by default), so uploaded documents survive
  service restarts.
- **Source attribution** — every answer includes the list of source files
  and page numbers it was based on.
- **Web UI** — a single-file, dependency-free HTML/CSS/JS page served at
  `GET /`: upload zone, chat window with sources, loading indicator.
- **Structured JSON logging** — search and generation timings are logged
  per request.
- **Typed & clean** — strict type hints, Pydantic v2 schemas,
  `pydantic-settings` configuration via `.env`, `ruff`-checked code, and a
  `pytest` test suite with mocked Ollama responses.

## How it works

```text
                    POST /upload (PDF)
Client ─────────────────────────────► FastAPI
                                          │
                          pypdf: text per page (filename + page kept)
                          RecursiveCharacterTextSplitter (chunk + overlap)
                          Ollama /api/embed  ──►  vectors
                                          │
                          FAISS index + chunk metadata ──► data/ (disk)

                    POST /ask  {"question": "..."}
Client ─────────────────────────────► FastAPI
                                          │
                          Ollama /api/embed (question) ──► vector
                          FAISS top-k similarity search
                          chunks ──► context string ("Source: file (page N)")
                                          │
                          Ollama /api/chat (strict system prompt)
                                          │
                          {"answer": "...", "sources": [{filename, page}]}
```

1. **Ingestion** (`POST /upload`) — the PDF is parsed page by page with
   `pypdf`, split into overlapping chunks with
   `RecursiveCharacterTextSplitter`, embedded through the Ollama
   `/api/embed` endpoint, and stored in a FAISS index persisted to disk.
2. **Retrieval** (`POST /ask`) — the question is embedded, the FAISS index
   returns the `TOP_K` most similar chunks, and they are assembled into a
   context string prefixed with their source file and page.
3. **Generation** — the context and question are sent to Ollama
   `/api/chat` with a system prompt that forbids using outside knowledge:
   the model must answer only from the provided context or state that the
   answer is not in the documents.

## Tech stack

| Layer        | Technology                                                        |
| ------------ | ----------------------------------------------------------------- |
| Language     | Python 3.12+                                                      |
| Web          | FastAPI, Uvicorn                                                  |
| Validation   | Pydantic v2, pydantic-settings                                    |
| LLM / Embed  | Ollama (`/api/chat`, `/api/embed`) via `httpx`                    |
| Vector store | FAISS (CPU)                                                       |
| PDF parsing  | `pypdf`                                                           |
| Chunking     | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)     |
| Tests / CI   | `pytest`, `pytest-asyncio`, `httpx`, `ruff`, GitHub Actions       |

Default models (configurable via `.env`):

- LLM: `qwen4:35b-a3b-q4_K_M`
- Embeddings: `qwen3-embedding:0.6b`

## Project structure

```text
rag-doc-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py          # settings from env / .env (pydantic-settings)
│   ├── schemas.py         # Pydantic request/response models
│   ├── rag_service.py     # PDF ingestion, chunking, embeddings, FAISS
│   ├── llm_client.py      # async Ollama chat client (strict system prompt)
│   ├── main.py            # FastAPI app: /, /health, /upload, /ask, logging
│   └── static/
│       └── index.html     # web UI (plain HTML/CSS/JS, no frameworks)
├── tests/
│   └── test_api.py        # API tests with mocked Ollama endpoints
├── .github/workflows/
│   └── ci.yml             # ruff + pytest on every push
├── start.bat              # Windows launcher: ollama serve + uvicorn
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Prerequisites

- **Python 3.12+**
- **Ollama** installed and running locally, with both models pulled:

  ```bash
  ollama pull qwen4:35b-a3b-q4_K_M
  ollama pull qwen3-embedding:0.6b
  ```

## Quick start

### Windows (one command)

Double-click **`start.bat`** (or run it from a terminal). It will:

1. find Python 3.12+ (preferring a local `.venv` if present),
2. install dependencies from `requirements.txt` if they are missing,
3. start `ollama serve` in a separate window if Ollama is not already
   running,
4. warn about any missing models (set `AUTO_PULL=1` inside the file to
   pull them automatically),
5. open the web UI in your browser and start the server with uvicorn.

Stop the server with `Ctrl+C`. `start.bat --no-pause` skips the pause on
error (useful for scripting).

### Manual local run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # optional: adjust the settings
ollama serve                  # in a separate terminal
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>.

### Docker

Ollama must be running **on the host**; the compose file points the
container at it via `host.docker.internal`.

```bash
docker compose up --build -d
```

Then open <http://localhost:8000>. Uploaded documents are persisted in
`./data` on the host via a volume mount.

## Usage

### Web UI

Open <http://localhost:8000>: use the upload zone to add a PDF, then ask
questions in the chat. Answers are shown together with their sources
(file name and page). API documentation is available at `/docs`.

### API

Health check:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Upload a document:

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf;type=application/pdf"
# {"filename":"document.pdf","chunks_added":12}
```

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the document say about deployment?"}'
# {
#   "answer": "The document explains that ...",
#   "sources": [{"filename": "document.pdf", "page": 3}]
# }
```

> Note: `/upload` and `/ask` require a running Ollama with both models
> available. `/` and `/health` work without it.

## Configuration

Settings are read from environment variables or a `.env` file
(see `.env.example`):

| Variable            | Default                  | Description                                  |
| ------------------- | ------------------------ | -------------------------------------------- |
| `OLLAMA_BASE_URL`   | `http://localhost:11434` | Base URL of the Ollama server                |
| `LLM_MODEL`         | `qwen4:35b-a3b-q4_K_M`   | Ollama chat model                            |
| `EMBEDDING_MODEL`   | `qwen3-embedding:0.6b`   | Ollama embedding model                       |
| `OLLAMA_TIMEOUT`    | `120.0`                  | HTTP timeout for Ollama calls, seconds       |
| `CHUNK_SIZE`        | `800`                    | Text chunk size, characters                  |
| `CHUNK_OVERLAP`     | `150`                    | Overlap between consecutive chunks           |
| `TOP_K`             | `4`                      | Number of chunks retrieved per question      |
| `FAISS_INDEX_PATH`  | `./data/faiss_index`     | Where the FAISS index is persisted           |
| `LOG_LEVEL`         | `INFO`                   | Logging level                                |

## Testing

```bash
python -m pytest -v
ruff check .
```

The test suite (`tests/test_api.py`) uses `httpx.AsyncClient` against the
FastAPI app with mocked Ollama `/api/embed` and `/api/chat` endpoints, so
it runs without a live Ollama server. CI (`.github/workflows/ci.yml`)
runs `ruff check` and `pytest` on every push.

## Notes & limitations

- **Single-process FAISS index.** The service keeps one in-process index;
  it is meant for local/pet use, not for multi-worker deployments.
- **Re-uploading appends.** Uploading the same PDF twice adds its chunks
  again (there is no de-duplication or delete endpoint yet).
- **No authentication.** Do not expose the service to untrusted networks
  as-is.
- **Local data stays local.** Uploaded documents are stored only in
  `data/` on your machine. The `data/` directory and `*.pdf` files are
  covered by `.gitignore` — never commit them (the chunk-metadata sidecar
  contains extracted document text).

## License

MIT — see [LICENSE](LICENSE).
