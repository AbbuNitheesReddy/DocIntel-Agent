import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.dependencies import (
    get_document_service,
    get_research_agent,
    get_scraper_service,
)
from src.api.schemas import (
    DocumentResponse,
    HealthResponse,
    MultiSourceSearchRequest,
    QueryRequest,
    QueryResponse,
    ScrapeBatchRequest,
    ScrapeResponse,
    ScrapeResultResponse,
    ScrapeUrlRequest,
    ScrapeWebsiteRequest,
    SessionResponse,
    SourceInfo,
    SourcesResponse,
    UploadResponse,
    WikipediaSearchRequest,
)
from src.ingestion.sources import available_sources
from src.config.settings import get_settings
from src.core.exceptions import DocIntelError
from src.core.logging import setup_logging
from src.ingestion.web_scraper import ScrapeError
from src.services.document_service import DocumentService
from src.services.scraper_service import ScraperService

logger = logging.getLogger(__name__)
_rate_buckets: dict[str, list[float]] = defaultdict(list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    document_service = get_document_service()
    if not document_service.list_documents():
        sample_pdf = (
            Path(__file__).resolve().parent.parent.parent
            / "data"
            / "raw"
            / "sample_pdfs"
            / "sample.pdf"
        )
        try:
            record = document_service.ingest_existing_path(sample_pdf)
            if record:
                logger.info("Seeded sample document: %s", record.filename)
        except Exception as exc:
            logger.warning("Sample document seed skipped: %s", exc)

    logger.info(
        "%s v%s ready | LLM=%s @ %s",
        settings.app_name,
        settings.app_version,
        settings.llm_model,
        settings.llm_base_url,
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    origins = [origin.strip() for origin in settings.cors_origins.split(",")]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        if request.url.path in {"/health", "/ready", "/"}:
            return await call_next(request)

        client_key = request.client.host if request.client else "anonymous"
        now = time.time()
        window = 60.0
        limit = settings.rate_limit_per_minute

        bucket = _rate_buckets[client_key]
        _rate_buckets[client_key] = [stamp for stamp in bucket if now - stamp < window]

        if len(_rate_buckets[client_key]) >= limit:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again shortly."},
            )

        _rate_buckets[client_key].append(now)
        return await call_next(request)

    @app.exception_handler(DocIntelError)
    async def docintel_exception_handler(_: Request, exc: DocIntelError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    @app.exception_handler(ScrapeError)
    async def scrape_error_handler(_: Request, exc: ScrapeError):
        return JSONResponse(
            status_code=422,
            content={"detail": f"Scrape failed for {exc.url}: {exc.reason}"},
        )

    # ── System ──────────────────────────────────────────────

    @app.get("/", response_model=HealthResponse, tags=["system"])
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(document_service: DocumentService = Depends(get_document_service)):
        return HealthResponse(
            status="healthy",
            app=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            documents_indexed=len(document_service.list_documents()),
            llm_model=settings.llm_model,
            llm_base_url=settings.llm_base_url,
        )

    @app.get("/ready", tags=["system"])
    def ready():
        return {"status": "ready"}

    # ── Sessions ────────────────────────────────────────────

    @app.post("/sessions", response_model=SessionResponse, tags=["sessions"])
    def create_session(agent=Depends(get_research_agent)):
        session_id = agent.session_service.create_session()
        return SessionResponse(session_id=session_id)

    # ── Documents ───────────────────────────────────────────

    @app.get("/documents", response_model=list[DocumentResponse], tags=["documents"])
    def list_documents(
        document_service: DocumentService = Depends(get_document_service),
    ):
        return [
            DocumentResponse(**record.__dict__)
            for record in document_service.list_documents()
        ]

    @app.post("/documents/upload", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        file: UploadFile = File(...),
        document_service: DocumentService = Depends(get_document_service),
    ):
        content = await file.read()
        record = document_service.ingest_pdf(file.filename or "upload.pdf", content)
        document = DocumentResponse(**record.__dict__)
        return UploadResponse(
            message="Document indexed successfully.",
            document=document,
        )

    # ── Web Scraper ─────────────────────────────────────────

    @app.post("/documents/scrape", response_model=ScrapeResponse, tags=["scraper"])
    def scrape_url_endpoint(
        request: ScrapeUrlRequest,
        scraper: ScraperService = Depends(get_scraper_service),
    ):
        result = scraper.scrape_single_url(request.url)
        return ScrapeResponse(
            message="URL scraped and indexed.",
            results=[ScrapeResultResponse(**result.__dict__)],
        )

    @app.post(
        "/documents/scrape/website", response_model=ScrapeResponse, tags=["scraper"]
    )
    def scrape_website_endpoint(
        request: ScrapeWebsiteRequest,
        scraper: ScraperService = Depends(get_scraper_service),
    ):
        results = scraper.scrape_website(request.base_url, max_pages=request.max_pages)
        return ScrapeResponse(
            message=f"Scraped {len(results)} pages.",
            results=[ScrapeResultResponse(**r.__dict__) for r in results],
        )

    @app.post(
        "/documents/scrape/batch", response_model=ScrapeResponse, tags=["scraper"]
    )
    def scrape_batch_endpoint(
        request: ScrapeBatchRequest,
        scraper: ScraperService = Depends(get_scraper_service),
    ):
        results = scraper.scrape_batch_urls(request.urls)
        return ScrapeResponse(
            message=f"Scraped {len(results)} URLs.",
            results=[ScrapeResultResponse(**r.__dict__) for r in results],
        )

    @app.post(
        "/documents/scrape/wikipedia",
        response_model=ScrapeResponse,
        tags=["scraper"],
    )
    def scrape_wikipedia_endpoint(
        request: WikipediaSearchRequest,
        scraper: ScraperService = Depends(get_scraper_service),
    ):
        results = scraper.scrape_with_wikipedia(
            request.query, max_pages=request.max_pages
        )
        return ScrapeResponse(
            message=f"Indexed {len(results)} Wikipedia pages for '{request.query}'.",
            results=[ScrapeResultResponse(**r.__dict__) for r in results],
        )

    @app.get("/sources", response_model=SourcesResponse, tags=["scraper"])
    def list_sources():
        return SourcesResponse(
            sources=[SourceInfo(**s) for s in available_sources()]
        )

    @app.post(
        "/documents/scrape/sources",
        response_model=ScrapeResponse,
        tags=["scraper"],
    )
    def scrape_multi_source(
        request: MultiSourceSearchRequest,
        scraper: ScraperService = Depends(get_scraper_service),
    ):
        results = scraper.search_and_ingest(
            request.query,
            sources=request.sources,
            max_per_source=request.max_per_source,
        )
        source_list = ",".join(request.sources) if request.sources else "all"
        return ScrapeResponse(
            message=f"Indexed {len(results)} pages from sources [{source_list}] for '{request.query}'.",
            results=[ScrapeResultResponse(**r.__dict__) for r in results],
        )

    # ── Agent ───────────────────────────────────────────────

    @app.post("/ask", response_model=QueryResponse, tags=["agent"])
    @app.post("/agent/query", response_model=QueryResponse, tags=["agent"])
    def ask_question(
        request: QueryRequest,
        agent=Depends(get_research_agent),
    ):
        result = agent.query(
            question=request.question,
            session_id=request.session_id,
            document_ids=request.document_ids,
            mode=request.mode,
        )
        return QueryResponse(
            answer=result.answer,
            sources=result.sources,
            mode=result.mode,
            iterations=result.iterations,
            session_id=result.session_id,
        )

    return app


app = create_app()
