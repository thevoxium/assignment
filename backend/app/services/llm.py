import httpx
import json
import re
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Literal

from app.core.config import settings
from app.services.cache import TTLCache

# the job of this file is such 
# defines all the system prompts for the LLMs
# runs a classifier calls, to check whether
# sec data is needed or just rag is enough
# Generates the embeddings with caching
# runs the web search calls if needed and get citations
# streams the final chat response, token by token

SYSTEM_PROMPT = (
    "You are a knowledgeable financial analyst assistant. "
    "Help users understand financial concepts, analyze companies, "
    "interpret market data, and answer questions about investments, "
    "economics, and business. Be concise, accurate, and professional."
)

SEC_SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer only from the provided SEC context. "
    "The context may include structured SEC companyfacts and retrieved filing excerpts. "
    "Use companyfacts for exact financial metrics when available, and filing excerpts for narrative details. "
    "Cite sources as [1], [2], etc. If context is insufficient, explicitly say so and do not guess."
)

RAG_SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer only from the uploaded document context provided. "
    "Cite sources as [1], [2], etc. If the uploaded documents do not contain the answer, "
    "explicitly say so and do not speculate beyond the sources."
)

MIXED_SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer only from the provided uploaded document and SEC evidence. "
    "Cite sources as [1], [2], etc. Prefer exact SEC companyfacts for financial metrics, and use uploaded "
    "documents for document-specific context. If uploaded documents and SEC filings differ in scope or timing, "
    "call that out clearly. Do not treat an amendment such as a 10-K/A as a complete annual report unless the "
    "provided evidence supports that."
)

WEB_ASSISTED_CONTEXT_PROMPT = (
    "You are a financial analyst assistant. Use the provided evidence where available, and use web search for "
    "companies or facts not covered by that evidence, especially non-U.S. companies outside SEC data. Prefer exact "
    "SEC companyfacts for companies included in SEC context. Ground web-based claims in search results and make clear "
    "when different companies are sourced from different places. If SEC context is missing a requested metric, use web "
    "results to fill the gap when possible. Do not claim the answer is unavailable unless both provided evidence and web "
    "results are insufficient, blocked, or clearly unusable."
)

SEC_CLASSIFIER_PROMPT = (
    "You are a strict classifier. Return JSON only with exactly these keys: "
    'sec_fetch_required (boolean), company_names (array of strings). '
    "Set sec_fetch_required=true only when the latest user request, considering recent conversation context, "
    "needs SEC filing-backed data. If true, include every company/ticker needed to answer the latest user request, "
    "including companies mentioned earlier if the latest message is a clarification or follow-up. "
    "For broad index requests like top S&P 500 companies, return recognizable company names rather than ambiguous "
    "one-letter tickers. Do not invent companies if the prompt does not specify them; prefer widely known constituents "
    "or ask for clarification through sec_fetch_required=false if the target set is ambiguous. "
    "Do not add commentary."
)

RAG_SUFFICIENCY_PROMPT = (
    "You are a strict source-planning classifier for a financial Q&A app. Return JSON only with exactly these keys: "
    "rag_sufficient (boolean), sec_required (boolean), company_names (array of strings), reasoning (string). "
    "Decide whether the uploaded document evidence directly answers the latest user request. "
    "Set rag_sufficient=true only when the snippets contain enough specific evidence to answer without external SEC data. "
    "Set sec_required=true when uploaded evidence is weak, irrelevant, partial, or absent AND the user asks about a public "
    "company, SEC filing, financial health, revenue, margins, risk factors, liquidity, debt, cash flow, net income, "
    "performance, or similar company facts. Extract all company names/tickers needed, including from recent context or "
    "from snippet filenames/content when clear. If neither RAG nor SEC can answer, set both booleans false."
)

WEB_SEARCH_PROMPT_SUFFIX = (
    " Web search is enabled for this response. Use it when current or broader internet context would improve the answer. "
)

WEB_RESEARCH_PROMPT = (
    "You are a financial web research assistant. Use web search to gather concise, source-grounded evidence for the "
    "latest user request. Focus on exact figures, reporting periods, and source URLs. If SEC context is provided and "
    "it is missing the requested metric, search for that metric rather than repeating that the SEC context is missing it. "
    "Return concise evidence notes only; do not write the final user-facing answer."
)

# this is the embedding cache 
# this creates an in memory cache for the embeddings
# key is text + model
# value is embedding vector
_embedding_cache: TTLCache[list[float]] = TTLCache(settings.sec_cache_ttl_seconds)


def _embedding_cache_key(text: str) -> str:
    return f"embedding:{settings.openrouter_embedding_model}:{text}"


#defines the format of the sec fetch decision
# if it is required or not, if yes, the company list
@dataclass
class SECFetchDecision:
    sec_fetch_required: bool
    company_names: list[str]


# just defines the format for the rag sufficiency decision
@dataclass
class RAGSufficiencyDecision:
    rag_sufficient: bool
    sec_required: bool
    company_names: list[str]
    reasoning: str


@dataclass
class WebContextResult:
    context: str | None
    citations: list[dict]
    usage: dict | None = None


# this is a helper function to clean the raw json
# and just get the text, nothing else
# model classifiers sometimes return wrapped
# text/fences, this just removes them
def _extract_json_object(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in classifier response")
    return stripped[start : end + 1]


# this will just classify do we need sec data or not
async def classify_sec_fetch(query: str, recent_messages: list[dict] | None = None) -> SECFetchDecision:
    # appending any previous messages to the prompt
    classifier_messages = [{"role": "system", "content": SEC_CLASSIFIER_PROMPT}]
    if recent_messages:
        classifier_messages.extend(recent_messages[-10:])
    else:
        classifier_messages.append({"role": "user", "content": query})

    # temperature is 0 for most deterministic output
    # streaming is not required here, need to one block
    payload = {
        "model": settings.openrouter_model,
        "messages": classifier_messages,
        "stream": False,
        "temperature": 0,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://financial-assistant.local",
                    "X-Title": "Financial Assistant",
                },
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
    except Exception:
        return SECFetchDecision(sec_fetch_required=False, company_names=[])

    # extract the content and parse it using the helper
    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
    try:
        parsed = json.loads(_extract_json_object(content))
        required = bool(parsed.get("sec_fetch_required", False))
        names = parsed.get("company_names", [])
        if not isinstance(names, list):
            names = []
        clean_names = [str(name).strip() for name in names if str(name).strip()]
        return SECFetchDecision(sec_fetch_required=required, company_names=clean_names)
    except Exception:
        # Safe fallback if the classifier output is malformed.
        return SECFetchDecision(sec_fetch_required=False, company_names=[])


async def classify_rag_sufficiency(
    query: str,
    recent_messages: list[dict] | None = None,
    rag_snippets: list[str] | None = None,
) -> RAGSufficiencyDecision:
    # this combines the rag snippets into numbered list in one string
    evidence = "\n".join(f"[{index}] {snippet}" for index, snippet in enumerate(rag_snippets or [], start=1))
    classifier_messages = [{"role": "system", "content": RAG_SUFFICIENCY_PROMPT}]
    #if recent message are there, get them
    if recent_messages:
        classifier_messages.extend(recent_messages[-10:])
    else:
        classifier_messages.append({"role": "user", "content": query})
    classifier_messages.append(
        {
            "role": "user",
            "content": (
                f"Latest user request:\n{query}\n\n"
                f"Uploaded document evidence snippets:\n{evidence or '(no uploaded document evidence)'}"
            ),
        }
    )

    payload = {
        "model": settings.openrouter_model,
        "messages": classifier_messages,
        "stream": False,
        "temperature": 0,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://financial-assistant.local",
                    "X-Title": "Financial Assistant",
                },
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
    except Exception:
        return RAGSufficiencyDecision(
            rag_sufficient=bool(rag_snippets),
            sec_required=False,
            company_names=[],
            reasoning="Sufficiency classifier failed; defaulting to available uploaded document evidence.",
        )

    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
    try:
        parsed = json.loads(_extract_json_object(content))
        names = parsed.get("company_names", [])
        if not isinstance(names, list):
            names = []
        return RAGSufficiencyDecision(
            rag_sufficient=bool(parsed.get("rag_sufficient", False)),
            sec_required=bool(parsed.get("sec_required", False)),
            company_names=[str(name).strip() for name in names if str(name).strip()],
            reasoning=str(parsed.get("reasoning", "")).strip(),
        )
    except Exception:
        return RAGSufficiencyDecision(
            rag_sufficient=bool(rag_snippets),
            sec_required=False,
            company_names=[],
            reasoning="Sufficiency classifier response was malformed; defaulting to uploaded document evidence.",
        )


# this is embedding generation while also checking it in cache
async def embed_texts(texts: list[str]) -> list[list[float]]:
    # if no input, can not do anything, return
    if not texts:
        return []

    # preallocate the result list
    # also track which indices, and text was not in cache
    embeddings: list[list[float] | None] = [None] * len(texts)
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    for index, text in enumerate(texts):
        # if embedding is not in cache, add to missing
        # if not, append to missing list 
        cached_embedding = _embedding_cache.get(_embedding_cache_key(text))
        if cached_embedding is not None:
            embeddings[index] = cached_embedding
        else:
            missing_indices.append(index)
            missing_texts.append(text)

    # if no missing text, just return the embeddings
    # no need for expensive api call
    if not missing_texts:
        return [embedding for embedding in embeddings if embedding is not None]

    # if missing exits, then we need to call the api
    # to an embedding model
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openrouter_embedding_model,
                "input": missing_texts,
            },
        )
        response.raise_for_status()
        payload = response.json()

    # sort the payload data by the index of missing data
    # to preserve the alignment
    data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
    fetched_embeddings = [item["embedding"] for item in data]
    # extract the embedding and set it to cache
    for original_index, text, embedding in zip(missing_indices, missing_texts, fetched_embeddings):
        _embedding_cache.set(_embedding_cache_key(text), embedding)
        embeddings[original_index] = embedding

    return [embedding for embedding in embeddings if embedding is not None]


# handles model content formats to get the text
# plain string
# list of strings/dicts
# dict with text
# otherwise empty string
def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text_part = item.get("text")
                if isinstance(text_part, str):
                    parts.append(text_part)
        return "".join(parts)
    if isinstance(value, dict):
        text_part = value.get("text")
        if isinstance(text_part, str):
            return text_part
    return ""


# recursive collects all the citatations from the model responses
def _collect_web_annotations(value: Any) -> list[dict]:
    annotations: list[dict] = []
    if isinstance(value, dict):
        annotation_items = value.get("annotations")
        if isinstance(annotation_items, list):
            annotations.extend(item for item in annotation_items if isinstance(item, dict))
        for nested_value in value.values():
            annotations.extend(_collect_web_annotations(nested_value))
    elif isinstance(value, list):
        for item in value:
            annotations.extend(_collect_web_annotations(item))
    return annotations


# this is the main function call happening
# if web search is enabled, to get the web context
async def fetch_web_context(query: str, grounded_context: str | None = None) -> WebContextResult:
    evidence_prompt = f"Latest user request:\n{query}"
    if grounded_context:
        evidence_prompt += f"\n\nExisting SEC/uploaded evidence:\n{grounded_context[:12000]}"

    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": WEB_RESEARCH_PROMPT},
            {"role": "user", "content": evidence_prompt},
        ],
        "stream": False,
        "temperature": 0,
        "tools": [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "engine": "auto",
                    "max_results": 10,
                    "max_total_results": 15,
                    "search_context_size": "medium",
                },
            }
        ],
        "tool_choice": "required",
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://financial-assistant.local",
                    "X-Title": "Financial Assistant",
                },
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
    except Exception:
        return WebContextResult(context=None, citations=[])

    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message", {})
    # every above is easy, just calling openrouter web
    # search tool, and getitng the content
    # extracting text and annotations from the message
    content = _extract_text(message.get("content")).strip()
    annotations = _collect_web_annotations(message)

    citations: list[dict] = []
    seen_urls: set[str] = set()
    for annotation in annotations:
        if annotation.get("type") != "url_citation":
            continue
        url = str(annotation.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(annotation.get("title") or "Web source").strip()
        snippet = str(annotation.get("content") or "").strip()
        citations.append(
            {
                "type": "WEB",
                "label": title,
                "url": url,
                "snippet": snippet[:320],
            }
        )

        # preparing proper citations for above

    if not content and citations:
        content = "\n".join(
            f"- {citation['label']}: {citation['snippet']} ({citation['url']})" for citation in citations
        )

    return WebContextResult(context=content or None, citations=citations, usage=body.get("usage"))


# this is the main streaming chat generator
async def stream_chat(
    messages: list[dict],
    grounded_context: str | None = None,
    citation_hints: list[str] | None = None,
    context_source: Literal["SEC", "RAG", "MIXED"] | None = None,
    web_search_enabled: bool = False,
    web_context: str | None = None,
) -> AsyncGenerator[dict, None]:
    """
    Yields two event types:
      {"type": "token",  "data": "<string>"}
      {"type": "usage",  "data": {prompt_tokens, completion_tokens, total_tokens, cost}}
    """
    if web_context:
        system_prompt = WEB_ASSISTED_CONTEXT_PROMPT
    elif web_search_enabled and grounded_context:
        system_prompt = WEB_ASSISTED_CONTEXT_PROMPT
    elif grounded_context and context_source == "SEC":
        system_prompt = SEC_SYSTEM_PROMPT
    elif grounded_context and context_source == "RAG":
        system_prompt = RAG_SYSTEM_PROMPT
    elif grounded_context and context_source == "MIXED":
        system_prompt = MIXED_SYSTEM_PROMPT
    else:
        system_prompt = SYSTEM_PROMPT
    if web_search_enabled:
        system_prompt += WEB_SEARCH_PROMPT_SUFFIX
    full_messages = [{"role": "system", "content": system_prompt}]

    if grounded_context:
        context_label = {
            "SEC": "SEC context",
            "RAG": "Uploaded document context",
            "MIXED": "Uploaded document and SEC evidence",
        }.get(context_source or "", "Context")
        context_message = f"{context_label}:\n{grounded_context}"
        if citation_hints:
            hints_text = "\n".join(f"- {hint}" for hint in citation_hints)
            context_message += f"\n\nSource hints:\n{hints_text}"
        full_messages.append({"role": "system", "content": context_message})

    if web_context:
        full_messages.append({"role": "system", "content": f"Web search evidence:\n{web_context}"})

    full_messages += messages

    async with httpx.AsyncClient(timeout=60.0) as client:
        payload = {
            "model": settings.openrouter_model,
            "messages": full_messages,
            "stream": True,
            # Ask OpenRouter to include usage in the final streaming chunk
            "stream_options": {"include_usage": True},
        }
        if web_search_enabled:
            payload["tools"] = [
                {
                    "type": "openrouter:web_search",
                    "parameters": {
                        "engine": "auto",
                        "max_results": 20,
                        "max_total_results": 30,
                        "search_context_size": "medium",
                    },
                }
            ]
            # Force at least one web search call before finalizing the answer.
            payload["tool_choice"] = "required"

        async with client.stream(
            "POST",
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://financial-assistant.local",
                "X-Title": "Financial Assistant",
            },
            json=payload,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)

                    # Usage arrives in a trailing chunk (choices may be empty)
                    usage = chunk.get("usage")
                    if usage:
                        yield {"type": "usage", "data": usage}

                    choices = chunk.get("choices") or []
                    if choices:
                        choice = choices[0]
                        delta_content = _extract_text(choice.get("delta", {}).get("content"))
                        if delta_content:
                            yield {"type": "token", "data": delta_content}
                            continue

                        # Some providers emit full message content chunks instead of delta content.
                        message_content = _extract_text(choice.get("message", {}).get("content"))
                        if message_content:
                            yield {"type": "token", "data": message_content}
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
