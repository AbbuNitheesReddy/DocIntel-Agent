from pydantic import BaseModel, Field, HttpUrl


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    document_ids: list[str] | None = None
    mode: str = Field(default="agent", pattern="^(agent|rag)$")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    mode: str
    iterations: int
    session_id: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: str


class UploadResponse(BaseModel):
    message: str
    document: DocumentResponse


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    environment: str
    documents_indexed: int
    llm_model: str
    llm_base_url: str


class SessionResponse(BaseModel):
    session_id: str


class ScrapeUrlRequest(BaseModel):
    url: str = Field(..., min_length=8)


class ScrapeWebsiteRequest(BaseModel):
    base_url: str = Field(..., min_length=8)
    max_pages: int = Field(default=10, ge=1, le=100)


class ScrapeBatchRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=50)


class ScrapeResultResponse(BaseModel):
    document_id: str
    url: str
    title: str
    word_count: int
    chunk_count: int
    scraped_at: str
    source: str = "direct"


class ScrapeResponse(BaseModel):
    message: str
    results: list[ScrapeResultResponse]


class WikipediaSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)
    max_pages: int = Field(default=3, ge=1, le=10)


class MultiSourceSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)
    sources: list[str] | None = Field(default=None)
    max_per_source: int = Field(default=2, ge=1, le=5)


class SourceInfo(BaseModel):
    name: str
    description: str
    available: bool


class SourcesResponse(BaseModel):
    sources: list[SourceInfo]
