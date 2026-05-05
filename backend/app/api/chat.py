import hashlib
import json
import re
from dataclasses import dataclass

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatRequest
from app.services.cache import TTLCache
from app.services.llm import fetch_web_context, stream_chat
from app.services.orchestrator import ChatOrchestrator
from app.core.config import settings

router = APIRouter()
chat_orchestrator = ChatOrchestrator()
final_answer_cache: TTLCache["CachedAnswer"] = TTLCache(settings.sec_cache_ttl_seconds)


@dataclass
class CachedAnswer:
    answer: str
    citations: list[dict] | None = None
    usage: dict | None = None
    source_fingerprint: str = ""


def _latest_user_query(messages: list[dict]) -> str:
    return next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")


def _normalize_query(query: str) -> str:
    normalized = query.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _hash_text(value: str | None) -> str:
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()


def _quick_final_cache_key(query: str, web_search_enabled: bool) -> str:
    return f"final-answer:sec:{web_search_enabled}:{_normalize_query(query)}"


def _grounded_final_cache_key(query: str, context_source: str | None, grounded_context: str | None, web_search_enabled: bool) -> str:
    return (
        f"final-answer:grounded:{web_search_enabled}:{context_source or 'general'}:"
        f"{_hash_text(grounded_context)}:{_normalize_query(query)}"
    )


@router.post("/chat")
async def chat(request: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    async def event_stream():
        try:
            recent_messages = messages[-10:]
            latest_query = _latest_user_query(messages)
            if latest_query and not request.web_search_enabled:
                cached_answer = final_answer_cache.get(_quick_final_cache_key(latest_query, request.web_search_enabled))
                if cached_answer:
                    yield f"data: {json.dumps({'status': 'Using cached answer...'})}\n\n"
                    yield f"data: {json.dumps({'token': cached_answer.answer})}\n\n"
                    if cached_answer.usage:
                        yield f"data: {json.dumps({'usage': cached_answer.usage})}\n\n"
                    if cached_answer.citations:
                        yield f"data: {json.dumps({'citations': cached_answer.citations})}\n\n"
                    return

            yield f"data: {json.dumps({'status': 'Thinking...'})}\n\n"

            orchestration_result = None
            async for event in chat_orchestrator.orchestrate(
                recent_messages,
                request.session_id,
                web_search_enabled=request.web_search_enabled,
            ):
                if event.type == "status":
                    yield f"data: {json.dumps({'status': event.data})}\n\n"
                elif event.type == "result":
                    orchestration_result = event.data

            if orchestration_result and orchestration_result.status == "clarification":
                yield f"data: {json.dumps({'token': orchestration_result.message or 'Please clarify your request.'})}\n\n"
                return

            llm_kwargs = {}
            citations_payload = orchestration_result.citations if orchestration_result else None
            if orchestration_result and orchestration_result.status == "ok":
                llm_kwargs["grounded_context"] = orchestration_result.grounded_context
                llm_kwargs["context_source"] = orchestration_result.context_source
                llm_kwargs["citation_hints"] = orchestration_result.citation_hints

            web_context = None
            if request.web_search_enabled and latest_query:
                yield f"data: {json.dumps({'status': 'Searching the web...'})}\n\n"
                web_result = await fetch_web_context(
                    latest_query,
                    orchestration_result.grounded_context if orchestration_result else None,
                )
                if web_result.context:
                    web_context = web_result.context
                    llm_kwargs["web_context"] = web_context
                if web_result.citations:
                    citations_payload = [*(citations_payload or []), *web_result.citations]

            safe_cache_key = None
            if latest_query and orchestration_result and orchestration_result.status == "ok" and not request.web_search_enabled:
                safe_cache_key = _grounded_final_cache_key(
                    latest_query,
                    orchestration_result.context_source,
                    orchestration_result.grounded_context,
                    request.web_search_enabled,
                )
                cached_answer = final_answer_cache.get(safe_cache_key)
                if cached_answer:
                    yield f"data: {json.dumps({'status': 'Using cached answer...'})}\n\n"
                    yield f"data: {json.dumps({'token': cached_answer.answer})}\n\n"
                    if cached_answer.usage:
                        yield f"data: {json.dumps({'usage': cached_answer.usage})}\n\n"
                    if cached_answer.citations:
                        yield f"data: {json.dumps({'citations': cached_answer.citations})}\n\n"
                    final_answer_cache.set(_quick_final_cache_key(latest_query, request.web_search_enabled), cached_answer)
                    return

            answer_text = ""
            usage_payload = None
            attempt_plan = (
                [(False, "Synthesizing answer from SEC and web evidence...")]
                if web_context
                else (
                    [
                        (True, "Searching the web..."),
                        (False, "Web search was slow or returned no text; retrying without web search..."),
                    ]
                    if request.web_search_enabled
                    else [(False, "Synthesizing answer...")]
                )
            )
            for use_web_search, status in attempt_plan:
                yield f"data: {json.dumps({'status': status})}\n\n"

                attempt_text = ""
                attempt_usage = None
                async for event in stream_chat(messages, web_search_enabled=use_web_search, **llm_kwargs):
                    if event["type"] == "token":
                        attempt_text += event["data"]
                        yield f"data: {json.dumps({'token': event['data']})}\n\n"
                    elif event["type"] == "usage":
                        attempt_usage = event["data"]

                if attempt_text:
                    answer_text = attempt_text
                    usage_payload = attempt_usage
                    if usage_payload:
                        yield f"data: {json.dumps({'usage': usage_payload})}\n\n"
                        if request.web_search_enabled:
                            search_calls = (
                                usage_payload.get("server_tool_use", {}).get("web_search_requests")
                                if isinstance(usage_payload, dict)
                                else None
                            )
                            if isinstance(search_calls, int):
                                yield f"data: {json.dumps({'status': f'Web searches used: {search_calls}'})}\n\n"
                    break

            if request.web_search_enabled and not answer_text:
                yield f"data: {json.dumps({'token': 'Web search is currently timing out; please try again in a moment or disable web search for this query.'})}\n\n"
                return
            if citations_payload:
                yield f"data: {json.dumps({'citations': citations_payload})}\n\n"
            if safe_cache_key and answer_text:
                cached_answer = CachedAnswer(
                    answer=answer_text,
                    citations=citations_payload,
                    usage=usage_payload,
                    source_fingerprint=_hash_text(orchestration_result.grounded_context if orchestration_result else None),
                )
                final_answer_cache.set(safe_cache_key, cached_answer)
                if orchestration_result and orchestration_result.context_source == "SEC":
                    final_answer_cache.set(_quick_final_cache_key(latest_query, request.web_search_enabled), cached_answer)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
