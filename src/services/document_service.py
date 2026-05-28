import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.config.settings import get_settings
from src.core.exceptions import DocumentNotFoundError, InvalidDocumentError
from src.embeddings.embedding_model import load_embedding_model
from src.preprocessing.text_chunker import chunk_documents
from src.vectorstore.chroma_store import add_documents, get_vector_store

logger = logging.getLogger(__name__)


@dataclass
class DocumentRecord:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DocumentRegistry:
    """Tracks ingested documents and persists metadata locally."""

    def __init__(self, registry_path: Path):
        self.registry_path = registry_path
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DocumentRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for item in payload:
                record = DocumentRecord(**item)
                self._records[record.document_id] = record
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            logger.warning("Could not load document registry: %s", exc)

    def _save(self) -> None:
        payload = [record.__dict__ for record in self._records.values()]
        self.registry_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(
            self._records.values(),
            key=lambda record: record.uploaded_at,
            reverse=True,
        )

    def get(self, document_id: str) -> DocumentRecord:
        record = self._records.get(document_id)
        if not record:
            raise DocumentNotFoundError(document_id)
        return record

    def register(self, record: DocumentRecord) -> None:
        self._records[record.document_id] = record
        self._save()


class DocumentService:
    def __init__(self):
        settings = get_settings()
        self.settings = settings
        self.upload_dir = settings.upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.registry = DocumentRegistry(settings.upload_dir / "registry.json")
        self.embedding = load_embedding_model()
        self.vector_store = get_vector_store(self.embedding)
        self._migrate_orphaned_registry()

    def _migrate_orphaned_registry(self) -> None:
        """Detect registry/vector-store mismatch and clean up orphans.

        After the v1 -> v2 collection migration, the registry may list documents
        that no longer exist in the new cosine-distance collection. Detect this
        and reset the registry once so /documents and /health show truth.
        """
        try:
            count = self.vector_store._collection.count()
        except Exception:
            return

        registered = len(self.registry._records)
        if registered > 0 and count == 0:
            logger.warning(
                "Registry has %d records but new vector collection is empty. "
                "Resetting registry — please re-upload PDFs and re-scrape URLs.",
                registered,
            )
            self.registry._records.clear()
            self.registry._save()

    def list_documents(self) -> list[DocumentRecord]:
        return self.registry.list_documents()

    def ingest_pdf(self, filename: str, content: bytes) -> DocumentRecord:
        if not filename.lower().endswith(".pdf"):
            raise InvalidDocumentError("Only PDF files are supported.")

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise InvalidDocumentError(
                f"File exceeds maximum size of {self.settings.max_upload_mb} MB."
            )

        if len(content) < 100:
            raise InvalidDocumentError("Uploaded file is empty or too small.")

        document_id = str(uuid.uuid4())
        safe_name = Path(filename).name
        stored_path = self.upload_dir / f"{document_id}_{safe_name}"
        stored_path.write_bytes(content)

        pages = self._load_pdf(stored_path)
        if not pages:
            stored_path.unlink(missing_ok=True)
            raise InvalidDocumentError("Could not extract text from PDF.")

        for page in pages:
            page.metadata["document_id"] = document_id
            page.metadata["source"] = safe_name

        chunks = chunk_documents(pages)
        chunk_count = add_documents(self.vector_store, chunks)

        record = DocumentRecord(
            document_id=document_id,
            filename=safe_name,
            page_count=len(pages),
            chunk_count=chunk_count,
        )
        self.registry.register(record)
        logger.info(
            "Ingested document %s (%s pages, %s chunks)",
            document_id,
            record.page_count,
            record.chunk_count,
        )
        return record

    def ingest_existing_path(self, pdf_path: Path) -> DocumentRecord | None:
        if not pdf_path.exists():
            return None
        content = pdf_path.read_bytes()
        return self.ingest_pdf(pdf_path.name, content)

    @staticmethod
    def _load_pdf(pdf_path: Path) -> list[Document]:
        loader = PyPDFLoader(str(pdf_path))
        return loader.load()

    def get_vector_store(self):
        return self.vector_store
