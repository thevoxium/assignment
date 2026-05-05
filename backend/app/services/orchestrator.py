import asyncio
import re
from dataclasses import dataclass
from typing import AsyncGenerator, Literal

from app.services.llm import classify_rag_sufficiency, classify_sec_fetch
from app.services.rag import RAGContextResult, rag_service
from app.services.sec import SECContextResult, SECService

# i got tired here, not writing any more comments, sigh. but enough to know what
# it is doing. anyways. it works. anshul sharma sign out. 

SourceType = Literal["RAG", "SEC", "MIXED"]


@dataclass
class SourceCitation:
    type: Literal["RAG", "SEC"]
    label: str
    url: str
    snippet: str


@dataclass
class EvidenceSource:
    source_type: Literal["RAG", "SEC"]
    context: str
    citations: list[SourceCitation]


@dataclass
class OrchestrationResult:
    status: Literal["ok", "clarification", "general"]
    context_source: SourceType | None = None
    grounded_context: str | None = None
    citation_hints: list[str] | None = None
    citations: list[dict] | None = None
    message: str | None = None


@dataclass
class OrchestrationEvent:
    type: Literal["status", "result"]
    data: str | OrchestrationResult | SECContextResult


def _rag_snippets(result: RAGContextResult | None) -> list[str]:
    if not result or not result.citations:
        return []
    return [f"{citation.label}: {citation.snippet}" for citation in result.citations]


def _rag_source(result: RAGContextResult) -> EvidenceSource:
    return EvidenceSource(
        source_type="RAG",
        context=result.context or "",
        citations=[
            SourceCitation(type="RAG", label=citation.label, url=citation.url, snippet=citation.snippet)
            for citation in (result.citations or [])
        ],
    )


def _sec_source(result: SECContextResult) -> EvidenceSource:
    return EvidenceSource(
        source_type="SEC",
        context=result.context or "",
        citations=[
            SourceCitation(type="SEC", label=citation.label, url=citation.url, snippet=citation.snippet)
            for citation in (result.citations or [])
        ],
    )


def _renumber_context(context: str, offset: int) -> str:
    if offset == 0:
        return context

    def replace(match: re.Match[str]) -> str:
        return f"[{int(match.group(1)) + offset}]"

    return re.sub(r"\[(\d+)\]", replace, context)


def _context_source(sources: list[EvidenceSource]) -> SourceType | None:
    source_types = {source.source_type for source in sources}
    if source_types == {"RAG"}:
        return "RAG"
    if source_types == {"SEC"}:
        return "SEC"
    if source_types:
        return "MIXED"
    return None


def _build_result(sources: list[EvidenceSource]) -> OrchestrationResult:
    context_parts: list[str] = []
    citations: list[dict] = []
    offset = 0

    for source in sources:
        heading = "Uploaded document evidence" if source.source_type == "RAG" else "SEC evidence"
        context_parts.append(f"{heading}:\n{_renumber_context(source.context, offset)}")
        for citation in source.citations:
            citations.append(
                {
                    "type": citation.type,
                    "label": citation.label,
                    "url": citation.url,
                    "snippet": citation.snippet,
                }
            )
        offset += len(source.citations)

    return OrchestrationResult(
        status="ok",
        context_source=_context_source(sources),
        grounded_context="\n\n".join(context_parts),
        citation_hints=[
            f"[{index}] {citation['type']} {citation['label']}: {citation['snippet']}"
            for index, citation in enumerate(citations, start=1)
        ],
        citations=citations,
    )


class ChatOrchestrator:
    def __init__(self, sec_service: SECService | None = None) -> None:
        self._sec_service = sec_service or SECService()

    async def orchestrate(
        self,
        messages: list[dict],
        session_id: str | None = None,
        web_search_enabled: bool = False,
    ) -> AsyncGenerator[OrchestrationEvent, None]:
        latest_query = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
        recent_messages = messages[-10:]
        sources: list[EvidenceSource] = []
        rag_result: RAGContextResult | None = None

        if rag_service.has_documents(session_id) and latest_query:
            yield OrchestrationEvent(type="status", data="Retrieving uploaded document context...")
            rag_result = await rag_service.retrieve(latest_query, session_id)
            yield OrchestrationEvent(type="status", data="Checking whether SEC data is needed...")
            decision = await classify_rag_sufficiency(latest_query, recent_messages, _rag_snippets(rag_result))

            if rag_result and rag_result.ok and decision.rag_sufficient and not decision.sec_required:
                sources.append(_rag_source(rag_result))
                yield OrchestrationEvent(type="result", data=_build_result(sources))
                return

            if rag_result and rag_result.ok:
                sources.append(_rag_source(rag_result))

            if decision.sec_required:
                company_names = await self._company_names(latest_query, recent_messages, decision.company_names)
                if not company_names:
                    yield OrchestrationEvent(
                        type="result",
                        data=OrchestrationResult(
                            status="clarification",
                            message="I need a company name or ticker to fetch SEC data. Please mention the company explicitly.",
                        ),
                    )
                    return
                yield OrchestrationEvent(type="status", data=f"Fetching SEC data for {', '.join(company_names)}...")
                sec_result = None
                async for event in self._fetch_sec_with_progress(
                    "\n".join(f"{message['role']}: {message['content']}" for message in recent_messages),
                    company_names,
                    allow_partial=web_search_enabled,
                ):
                    if event.type == "status":
                        yield event
                    elif isinstance(event.data, SECContextResult):
                        sec_result = event.data
                if sec_result is None:
                    yield OrchestrationEvent(
                        type="result",
                        data=OrchestrationResult(status="clarification", message="I could not fetch the requested SEC data."),
                    )
                    return
                if not sec_result.ok:
                    if web_search_enabled:
                        yield OrchestrationEvent(
                            type="result",
                            data=_build_result(sources) if sources else OrchestrationResult(status="general"),
                        )
                        return
                    yield OrchestrationEvent(
                        type="result",
                        data=OrchestrationResult(
                            status="clarification",
                            message=sec_result.clarification or "I could not fetch the requested SEC data.",
                        ),
                    )
                    return
                if sec_result.cache_hit:
                    yield OrchestrationEvent(type="status", data="Using cached SEC data...")
                sources.append(_sec_source(sec_result))
                yield OrchestrationEvent(type="result", data=_build_result(sources))
                return

            if sources:
                yield OrchestrationEvent(type="result", data=_build_result(sources))
                return

            yield OrchestrationEvent(
                type="result",
                data=OrchestrationResult(
                    status="clarification",
                    message="I could not find enough relevant uploaded-document evidence for that. Please upload a more relevant document or mention a company/ticker so I can fetch SEC data.",
                ),
            )
            return

        yield OrchestrationEvent(type="status", data="Checking whether SEC data is needed...")
        sec_decision = await classify_sec_fetch(latest_query, recent_messages) if latest_query else None
        if sec_decision and sec_decision.sec_fetch_required:
            resolved_company_names = await self._company_names(latest_query, recent_messages, sec_decision.company_names)
            if not resolved_company_names:
                yield OrchestrationEvent(
                    type="result",
                    data=OrchestrationResult(
                        status="clarification",
                        message=(
                            "I need a company name or ticker to fetch SEC data. "
                            "Please mention the company explicitly."
                        ),
                    ),
                )
                return
            yield OrchestrationEvent(type="status", data=f"Fetching SEC data for {', '.join(resolved_company_names)}...")
            sec_result = None
            async for event in self._fetch_sec_with_progress(
                "\n".join(f"{message['role']}: {message['content']}" for message in recent_messages),
                resolved_company_names,
                allow_partial=web_search_enabled,
            ):
                if event.type == "status":
                    yield event
                elif isinstance(event.data, SECContextResult):
                    sec_result = event.data
            if sec_result is None:
                yield OrchestrationEvent(
                    type="result",
                    data=OrchestrationResult(status="clarification", message="I could not fetch SEC data for the requested companies."),
                )
                return
            if not sec_result.ok:
                if web_search_enabled:
                    yield OrchestrationEvent(type="result", data=OrchestrationResult(status="general"))
                    return
                yield OrchestrationEvent(
                    type="result",
                    data=OrchestrationResult(
                        status="clarification",
                        message=sec_result.clarification or f"I could not fetch SEC data for {', '.join(resolved_company_names)}.",
                    ),
                )
                return
            if sec_result.cache_hit:
                yield OrchestrationEvent(type="status", data="Using cached SEC data...")
            yield OrchestrationEvent(type="result", data=_build_result([_sec_source(sec_result)]))
            return

        yield OrchestrationEvent(type="result", data=OrchestrationResult(status="general"))

    async def _company_names(
        self,
        latest_query: str,
        recent_messages: list[dict],
        company_names: list[str],
    ) -> list[str]:
        if company_names:
            return company_names
        fallback_decision = await classify_sec_fetch(latest_query, recent_messages)
        return fallback_decision.company_names

    async def _fetch_sec_with_progress(
        self,
        query: str,
        company_names: list[str],
        allow_partial: bool = False,
    ) -> AsyncGenerator[OrchestrationEvent, None]:
        progress_queue: asyncio.Queue[str] = asyncio.Queue()

        async def progress_callback(message: str) -> None:
            await progress_queue.put(message)

        task = asyncio.create_task(
            self._sec_service.build_context_for_companies(
                query,
                company_names,
                allow_partial=allow_partial,
                progress_callback=progress_callback,
            )
        )
        last_status = ""

        while not task.done():
            try:
                status = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if status and status != last_status:
                last_status = status
                yield OrchestrationEvent(type="status", data=status)

        while not progress_queue.empty():
            status = progress_queue.get_nowait()
            if status and status != last_status:
                last_status = status
                yield OrchestrationEvent(type="status", data=status)

        yield OrchestrationEvent(type="result", data=await task)

    async def warm_sec_cache(self) -> None:
        await self._sec_service.warm_common_companies()

    async def _fetch_sec(
        self,
        latest_query: str,
        recent_messages: list[dict],
        company_names: list[str],
    ) -> OrchestrationResult:
        resolved_company_names = await self._company_names(latest_query, recent_messages, company_names)
        if not resolved_company_names:
            return OrchestrationResult(
                status="clarification",
                message=(
                    "I need a company name or ticker to fetch SEC data. "
                    "Please mention the company explicitly."
                ),
            )

        companies = ", ".join(resolved_company_names)
        # The caller streams this status before invoking the SEC fetch for visibility.
        sec_result = await self._sec_service.build_context_for_companies(
            "\n".join(f"{message['role']}: {message['content']}" for message in recent_messages),
            resolved_company_names,
        )
        if not sec_result.ok:
            return OrchestrationResult(
                status="clarification",
                message=sec_result.clarification or f"I could not fetch SEC data for {companies}.",
            )
        return _build_result([_sec_source(sec_result)])
