import hashlib
import mimetypes
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import chromadb
from pypdf import PdfReader

from app.core.config import settings
from app.services.llm import embed_texts

FINANCIAL_HEALTH_TERMS = (
    "financial health",
    "revenue",
    "margin",
    "gross margin",
    "operating margin",
    "liquidity",
    "cash flow",
    "debt",
    "net income",
    "operating income",
    "profitability",
    "risk factors",
    "management discussion and analysis",
    "MD&A",
)

FINANCIAL_HEALTH_TRIGGERS = {
    "financial health",
    "performance",
    "revenue",
    "margin",
    "liquidity",
    "cash flow",
    "debt",
    "income",
    "profit",
    "risk",
    "mda",
    "md&a",
}


@dataclass
class RAGCitation:
    type: str
    label: str
    url: str
    snippet: str
    distance: float | None = None


@dataclass
class RAGContextResult:
    ok: bool
    context: str | None = None
    citations: list[RAGCitation] | None = None
    reason: str | None = None


@dataclass
class DocumentIngestResult:
    document_id: str
    filename: str
    chunks_indexed: int


@dataclass
class TextChunk:
    text: str
    page_number: int | None = None


def _safe_filename(filename: str) -> str:
    cleaned = Path(filename).name.strip()
    return cleaned or "uploaded-document"


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")


def _extract_pdf_pages(data: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(BytesIO(data))
    pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))
    return pages


def _normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text:
        return []

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(chunk_size - overlap, 1)
            for start in range(0, len(paragraph), step):
                chunk = paragraph[start : start + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            current = paragraph

    if current:
        chunks.append(current.strip())

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = []
    for index, chunk in enumerate(chunks):
        if index == 0:
            overlapped.append(chunk)
            continue
        prefix = chunks[index - 1][-overlap:].strip()
        overlapped.append(f"{prefix}\n\n{chunk}".strip() if prefix else chunk)
    return overlapped


def _content_type_for(filename: str, content_type: str | None) -> str:
    if content_type:
        return content_type
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _expand_financial_query(query: str) -> str:
    normalized = query.lower()
    if not any(trigger in normalized for trigger in FINANCIAL_HEALTH_TRIGGERS):
        return query
    return f"{query}\n\nRelated financial concepts: {', '.join(FINANCIAL_HEALTH_TERMS)}"


def _lexical_financial_score(text: str, query: str) -> int:
    normalized_query = query.lower()
    normalized_text = text.lower()
    query_terms = [term for term in re.findall(r"[a-zA-Z][a-zA-Z&]+", normalized_query) if len(term) > 2]
    score = sum(normalized_text.count(term) for term in query_terms)
    if any(trigger in normalized_query for trigger in FINANCIAL_HEALTH_TRIGGERS):
        score += sum(2 for term in FINANCIAL_HEALTH_TERMS if term.lower() in normalized_text)
    return score


class RAGService:
    def __init__(self) -> None:
        persist_path = Path(settings.chroma_persist_path)
        if not persist_path.is_absolute():
            persist_path = Path.cwd() / persist_path
        persist_path.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(persist_path))
        self._collection = self._client.get_or_create_collection(
            name=settings.rag_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _session_where(self, session_id: str) -> dict[str, str]:
        normalized_session_id = session_id.strip()
        if not normalized_session_id:
            raise ValueError("Missing document session id.")
        return {"session_id": normalized_session_id}

    def has_documents(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        payload = self._collection.get(where=self._session_where(session_id), limit=1, include=["metadatas"])
        return bool(payload.get("ids"))

    def list_documents(self, session_id: str) -> list[dict]:
        payload = self._collection.get(where=self._session_where(session_id), include=["metadatas"])
        documents: dict[str, dict] = {}
        for metadata in payload.get("metadatas", []) or []:
            if not metadata:
                continue
            document_id = str(metadata.get("document_id", ""))
            if not document_id:
                continue
            entry = documents.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "filename": metadata.get("filename", "Uploaded document"),
                    "chunks_indexed": 0,
                },
            )
            entry["chunks_indexed"] += 1
        return sorted(documents.values(), key=lambda item: item["filename"])

    async def ingest_upload(
        self,
        filename: str,
        content_type: str | None,
        data: bytes,
        session_id: str,
    ) -> DocumentIngestResult:
        normalized_session_id = session_id.strip()
        if not normalized_session_id:
            raise ValueError("Missing document session id.")

        filename = _safe_filename(filename)
        if not data:
            raise ValueError("Uploaded file is empty.")
        if len(data) > settings.max_upload_bytes:
            raise ValueError(f"Uploaded file exceeds the {settings.max_upload_bytes} byte limit.")

        chunks = self._extract_chunks(filename, content_type, data)
        if not chunks:
            raise ValueError("No readable text could be extracted from the uploaded file.")

        document_hash = hashlib.sha256(data).hexdigest()[:16]
        document_id = f"{document_hash}-{uuid4().hex[:8]}"
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = await self._embed_in_batches(chunk_texts)
        if len(embeddings) != len(chunks):
            raise ValueError("Embedding provider returned an unexpected number of vectors.")

        ids = [f"{document_id}:{index}" for index in range(len(chunks))]
        metadatas = []
        for index, chunk in enumerate(chunks):
            metadata = {
                "source_type": "RAG",
                "session_id": normalized_session_id,
                "document_id": document_id,
                "filename": filename,
                "chunk_index": index,
                "content_type": _content_type_for(filename, content_type),
            }
            if chunk.page_number is not None:
                metadata["page_number"] = chunk.page_number
            metadatas.append(metadata)

        self._collection.add(ids=ids, embeddings=embeddings, documents=chunk_texts, metadatas=metadatas)
        return DocumentIngestResult(document_id=document_id, filename=filename, chunks_indexed=len(chunks))

    async def retrieve(self, query: str, session_id: str | None) -> RAGContextResult:
        if not session_id or not self.has_documents(session_id):
            return RAGContextResult(ok=False, reason="no_documents")
        if not query.strip():
            return RAGContextResult(ok=False, reason="empty_query")

        expanded_query = _expand_financial_query(query)
        query_embedding = (await embed_texts([expanded_query]))[0]
        candidate_count = max(settings.rag_top_k * settings.rag_candidate_multiplier, settings.rag_top_k)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_count,
            where=self._session_where(session_id),
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        if not documents:
            return RAGContextResult(ok=False, reason="no_matches")

        candidates = [
            (document, metadata or {}, float(distance))
            for document, metadata, distance in zip(documents, metadatas, distances)
            if float(distance) <= settings.rag_max_distance
        ]
        if not candidates:
            return RAGContextResult(ok=False, reason="low_relevance")

        ranked_candidates = sorted(
            candidates,
            key=lambda item: (item[2], -_lexical_financial_score(item[0], query)),
        )[: settings.rag_top_k]

        context_parts: list[str] = []
        citations: list[RAGCitation] = []
        for index, (document, metadata, distance) in enumerate(ranked_candidates, start=1):
            filename = str(metadata.get("filename", "Uploaded document"))
            chunk_index = int(metadata.get("chunk_index", index - 1))
            page_number = self._metadata_page_number(metadata)
            location = f"page {page_number}, chunk {chunk_index + 1}" if page_number else f"chunk {chunk_index + 1}"
            label = f"{filename} — {location} [{index}]"
            snippet = document[:240].strip()
            citations.append(RAGCitation(type="RAG", label=label, url="", snippet=snippet, distance=distance))
            context_parts.append(f"[{index}] {filename}, {location}:\n{document}")

        return RAGContextResult(
            ok=True,
            context="Retrieved uploaded document excerpts:\n\n" + "\n\n".join(context_parts),
            citations=citations,
        )

    def _extract_chunks(self, filename: str, content_type: str | None, data: bytes) -> list[TextChunk]:
        normalized_content_type = _content_type_for(filename, content_type).lower()
        suffix = Path(filename).suffix.lower()

        if suffix == ".pdf" or normalized_content_type == "application/pdf":
            chunks: list[TextChunk] = []
            for page_number, page_text in _extract_pdf_pages(data):
                for chunk in _chunk_text(
                    _normalize_text(page_text),
                    chunk_size=settings.rag_chunk_size,
                    overlap=settings.rag_chunk_overlap,
                ):
                    chunks.append(TextChunk(text=chunk, page_number=page_number))
            return chunks
        if suffix in {".txt", ".md", ".markdown"} or normalized_content_type.startswith("text/"):
            return [
                TextChunk(text=chunk)
                for chunk in _chunk_text(
                    _normalize_text(_decode_text(data)),
                    chunk_size=settings.rag_chunk_size,
                    overlap=settings.rag_chunk_overlap,
                )
            ]

        raise ValueError("Unsupported file type. Upload a PDF, TXT, or Markdown file.")

    def _metadata_page_number(self, metadata: dict) -> int | None:
        raw_page = metadata.get("page_number")
        if raw_page in (None, ""):
            return None
        try:
            page_number = int(raw_page)
        except (TypeError, ValueError):
            return None
        return page_number if page_number > 0 else None

    async def _embed_in_batches(self, chunks: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch_size = max(settings.rag_embedding_batch_size, 1)
        for start in range(0, len(chunks), batch_size):
            embeddings.extend(await embed_texts(chunks[start : start + batch_size]))
        return embeddings


rag_service = RAGService()
