# DocIntel Agent

**Production-grade agentic RAG assistant — fully local, multi-source, citation-grounded.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Upload PDFs, scrape the web, index content into a vector store, and ask questions through a bounded agent that **plans → fetches → retrieves → synthesizes** grounded answers with source citations. No cloud API keys required — runs on [Ollama](https://ollama.com), vLLM, or llama.cpp.

**Verified:** `bash scripts/server_eval.sh` — **12/12 checks** (GPU, Ollama, health, scrape, agent/RAG query, pytest).

---

## About The Project

Most RAG tutorials stop at *upload a PDF → ask a question*. DocIntel Agent is built for **real deployment**: multi-source ingestion, agentic reasoning, open-model compatibility, and production operations out of the box.

**What problem it solves**

- LLMs hallucinate on private or recent knowledge → RAG grounds answers in your documents and the web.
- Single-source demos miss coding, research, and encyclopedic content → five pluggable knowledge providers.
- Local open models break structured JSON planning → built-in JSON repair and retry for the planner step.
- Operators need proof it works on real hardware → automated server eval script and health/readiness probes.

**How it differs from typical RAG systems**

| Capability | Typical RAG demo | DocIntel Agent |
|------------|------------------|----------------|
| **LLM** | OpenAI / Anthropic required | Ollama, vLLM, llama.cpp (OpenAI-compatible API) |
| **Sources** | PDF only | PDF + URL + crawl + Wikipedia, arXiv, GitHub, Stack Overflow, GeeksforGeeks |
| **Query** | One-shot retrieve → generate | Agentic loop **or** fast RAG mode |
| **Citations** | Often missing | Filename, page/URL, excerpt per source |
| **Sessions** | Stateless | TTL-based conversation memory |
| **Ops** | Basic demo | Rate limits, Docker, K8s, CI, `server_eval.sh` |

**Agent loop (bounded, cost-aware)**

1. **Plan** — smaller LLM picks search query and knowledge sources (with JSON repair).
2. **Fetch** — ingest from Wikipedia, arXiv, GitHub, Stack Overflow, GeeksforGeeks, or direct URLs.
3. **Retrieve** — cosine-scored semantic search over ChromaDB (PDFs + web).
4. **Synthesize** — main LLM answers with inline citations; confidence-aware when evidence is weak.

```text
 PDF Upload ──┐     ┌── Web / Multi-source providers
              ▼     ▼
         Chunk + Embed (local) ──► ChromaDB ──► Retriever ──► Answer + Sources
              ▲                    ▲
         Agent Planner (JSON) ─────┘
```

Extend ingestion by adding a `SourceProvider` under `src/ingestion/sources/` — no orchestrator changes required.

---

## Built With

| Layer | Technology |
|-------|------------|
| **LLM** | [Ollama](https://ollama.com) / vLLM / llama.cpp (OpenAI-compatible) |
| **Models (tested)** | `qwen3:14b` (synthesis), `qwen2.5:7b` (planner) |
| **Embeddings** | [Sentence Transformers](https://www.sbert.net/) — `all-MiniLM-L6-v2` (normalized, CPU) |
| **Vector DB** | [ChromaDB](https://www.trychroma.com/) (cosine distance) |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) + Pydantic Settings |
| **Frontend** | [Streamlit](https://streamlit.io/) |
| **RAG / agents** | LangChain components + custom orchestrator |
| **Scraping** | BeautifulSoup, requests |
| **Deploy** | Docker Compose, Kubernetes, GitHub Actions, Jenkins |

**Reference hardware (validated)**

| Resource | Spec used in eval |
|----------|------------------|
| GPU | NVIDIA RTX A6000 (46 GB VRAM) |
| RAM | 62 GB |
| CUDA | 12.9 |
| OS | Linux |

---

## Getting Started

### Prerequisites

- **Python** 3.10+
- **[Ollama](https://ollama.com)** (or vLLM / llama.cpp with an OpenAI-compatible endpoint)
- **RAM** 16 GB minimum; **32 GB+** recommended for 14B models
- **GPU** 24 GB+ VRAM recommended (CPU-only possible with smaller models)

Install Ollama and pull models:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:14b
ollama pull qwen2.5:7b
```

### Installation

```bash
git clone https://github.com/AbbuNitheesReddy/DocIntel-Agent.git
cd DocIntel-Agent

python3 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` — minimal local setup:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:14b
LLM_API_KEY=ollama
PLANNER_MODEL=qwen2.5:7b
RETRIEVAL_SCORE_THRESHOLD=0.30
```

Start services:

```bash
# Terminal 1 — API
python run.py

# Terminal 2 — UI
streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501
```

| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| UI | http://localhost:8501 |

Verify everything:

```bash
bash scripts/server_eval.sh
```

Docker (optional):

```bash
docker compose up --build
```

---

## Usage

### Streamlit UI

1. Open http://localhost:8501
2. Upload a PDF or use **Knowledge Sources** → multi-source search
3. Ask a question in **agent** mode (plan + fetch + answer) or **rag** mode (fast single-step)

### API examples

**Health check**

```bash
curl http://localhost:8000/health
```

**Index a web page**

```bash
curl -X POST http://localhost:8000/documents/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}'
```

**Multi-source ingest (Wikipedia + arXiv + more)**

```bash
curl -X POST http://localhost:8000/documents/scrape/sources \
  -H "Content-Type: application/json" \
  -d '{
    "query": "mixture of experts transformers",
    "sources": ["arxiv", "wikipedia", "stackoverflow"],
    "max_per_source": 2
  }'
```

**Agent query (auto-picks sources)**

```bash
curl -X POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I implement quicksort in Python with examples?",
    "mode": "agent"
  }'
```

**Fast RAG mode**

```bash
curl -X POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the indexed documents", "mode": "rag"}'
```

**List knowledge providers**

```bash
curl http://localhost:8000/sources
```

### Knowledge sources

| Source | Best for | Method |
|--------|----------|--------|
| **wikipedia** | Facts, definitions, history | MediaWiki OpenSearch API |
| **arxiv** | CS / ML / physics papers | arXiv Atom API |
| **github** | Repos, READMEs, libraries | GitHub search API (no key) |
| **stackoverflow** | Code Q&A, debugging | Stack Exchange API v2.3 |
| **geeksforgeeks** | Algorithms, tutorials | Site-restricted search + scrape |

### Run tests

```bash
pytest -q
```

---

<details>
<summary><b>Configuration reference</b></summary>

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | LLM endpoint |
| `LLM_MODEL` | `qwen3:14b` | Synthesis model |
| `PLANNER_MODEL` | `qwen2.5:7b` | Planner (JSON); empty = use main model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embeddings |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.30` | Min cosine relevance to count as “strong” evidence |
| `MIN_RELEVANT_DOCS` | `2` | Triggers web fetch if fewer docs pass threshold |
| `AGENT_MAX_ITERATIONS` | `5` | Agent loop cap |
| `SCRAPER_MAX_PAGES` | `20` | Max pages per website crawl |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-IP API throttle |

**Switch provider** — change three vars for any OpenAI-compatible backend (Ollama, vLLM, llama.cpp, OpenAI).

> **RAM note:** `qwen2.5:32b` needs ~68 GB system RAM for Ollama’s allocator. On 62 GB hosts, use `qwen3:14b` (~15 GB).

</details>

<details>
<summary><b>API reference</b></summary>

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Status, model, document count |
| `GET` | `/ready` | Readiness probe |
| `POST` | `/sessions` | Create chat session |
| `GET` | `/documents` | List indexed documents |
| `POST` | `/documents/upload` | Upload PDF |
| `POST` | `/documents/scrape` | Scrape single URL |
| `POST` | `/documents/scrape/website` | Crawl site (sitemap + links) |
| `POST` | `/documents/scrape/batch` | Batch URLs |
| `POST` | `/documents/scrape/wikipedia` | Wikipedia-only search |
| `POST` | `/documents/scrape/sources` | Multi-source search + index |
| `GET` | `/sources` | List providers |
| `POST` | `/agent/query` | Agent or RAG query |
| `POST` | `/ask` | Alias for `/agent/query` |

</details>

<details>
<summary><b>Recommended models by VRAM</b></summary>

| VRAM | Model | Quantization | System RAM (approx.) |
|------|-------|--------------|----------------------|
| 24 GB | Qwen2.5-14B | Q4_K_M | ~20 GB |
| 46 GB | Qwen3-14B | Q4_K_M | ~15 GB |
| 46 GB | Qwen2.5-32B | Q4_K_M | ~68 GB |
| 80 GB | Qwen2.5-72B | Q5_K_M | ~50 GB |

</details>

<details>
<summary><b>Project structure</b></summary>

```text
src/
  agent/           # Orchestrator, prompts, JSON repair
  api/             # FastAPI app and schemas
  config/          # Pydantic settings
  core/            # Logging, exceptions
  ingestion/       # PDF loader, web scraper, source providers
  services/        # Document, session, scraper services
  embeddings/      # HuggingFace embeddings
  vectorstore/     # Chroma (cosine, v2 collection)
  retrieval/       # Score-aware retriever
  llm/             # Provider-agnostic LLM client
ui/                # Streamlit frontend
tests/             # pytest suite
scripts/           # server_eval.sh
k8s/               # Kubernetes manifests
```

</details>

---

## Roadmap

- [ ] Cross-encoder reranker after vector retrieval
- [ ] Optional Playwright provider for JS-heavy sites
- [ ] Migrate `PyPDFLoader` off deprecated `langchain-community`
- [ ] Document deduplication at ingest (same URL → single `document_id`)
- [ ] Prometheus metrics + Grafana dashboard
- [ ] Additional `SourceProvider` plugins (MDN, arXiv PDF full-text, Hacker News)

See [open issues](https://github.com/AbbuNitheesReddy/DocIntel-Agent/issues) for tracked work.

---

## Contributing

Contributions make open source better. If this project helps you, consider starring the repo.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests: `pytest -q` and, if possible, `bash scripts/server_eval.sh`
4. Commit with a clear message (`git commit -m 'Add amazing feature'`)
5. Push and open a Pull Request

Please open an issue first for large changes (new providers, breaking API changes).

**Code areas welcome**

- New `SourceProvider` implementations under `src/ingestion/sources/`
- Retrieval quality (reranking, chunking)
- Tests and docs

---

## Contact

- **Issues:** [GitHub Issues](https://github.com/AbbuNitheesReddy/DocIntel-Agent/issues)
- **Discussions:** [GitHub Discussions](https://github.com/AbbuNitheesReddy/DocIntel-Agent/discussions)
- **Project link:** https://github.com/AbbuNitheesReddy/DocIntel-Agent

---

## License

Distributed under the MIT License. See `LICENSE` for more information.
