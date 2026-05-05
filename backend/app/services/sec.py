import asyncio
import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from math import sqrt
from typing import Any, Awaitable, Callable

import httpx

from app.core.config import settings
from app.services.cache import CacheStats, TTLCache
from app.services.company_resolver import CompanyRecord, CompanyResolver, CompanyResolution
from app.services.llm import embed_texts


SEC_BASE = "https://www.sec.gov"
SEC_DATA_BASE = "https://data.sec.gov"
TARGET_FORMS = ("10-K", "10-Q")
MAX_RAG_CANDIDATES = 25
RAG_TOP_K_PER_COMPANY = 3
ProgressCallback = Callable[[str], Awaitable[None]]
COMMON_SP500_COMPANIES = (
    "Apple",
    "Microsoft",
    "Alphabet",
    "Amazon",
    "NVIDIA",
    "Meta Platforms",
    "Tesla",
    "Berkshire Hathaway",
    "Broadcom",
    "Eli Lilly",
    "JPMorgan Chase",
    "Visa",
    "Exxon Mobil",
    "UnitedHealth Group",
    "Mastercard",
    "Johnson & Johnson",
    "Procter & Gamble",
    "Home Depot",
    "Costco",
    "Merck",
    "AbbVie",
    "Salesforce",
    "Bank of America",
    "Netflix",
    "Coca-Cola",
    "PepsiCo",
    "Walmart",
    "Adobe",
    "Cisco",
    "Oracle",
)
FACT_METRICS = {
    "Revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ),
    "Net income": ("NetIncomeLoss",),
    "Operating income": ("OperatingIncomeLoss",),
    "Gross profit": ("GrossProfit",),
    "Operating cash flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "Capital expenditures / purchases of PP&E": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquirePropertyAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
}


@dataclass
class Citation:
    label: str
    url: str
    snippet: str


@dataclass
class SECContextResult:
    ok: bool
    reason: str | None = None
    context: str | None = None
    citations: list[Citation] | None = None
    clarification: str | None = None
    cache_hit: bool = False


@dataclass
class SECCompanyData:
    company: CompanyRecord
    facts_url: str
    facts_context: str | None
    filing: dict[str, str]
    filing_chunks: list[str]
    filing_chunk_embeddings: list[list[float]] | None = None


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data and data.strip():
            self._parts.append(data.strip())

    def text(self) -> str:
        return " ".join(self._parts)


def _normalize_query_terms(query: str) -> list[str]:
    text = query.lower()
    text = text.replace("'s", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    terms = [term for term in text.split() if len(term) > 2]
    return [term for term in terms if term not in {"what", "which", "from", "with", "about", "latest"}]


def _lexical_score(text: str, query: str) -> int:
    normalized = text.lower()
    return sum(normalized.count(term) for term in _normalize_query_terms(query))


def _chunk_text(text: str, chunk_size: int = 1400, overlap: int = 150) -> list[str]:
    if not text:
        return []
    chunks: list[str] = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans = sorted(spans)
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _prioritized_filing_text_for_chunks(filing_text: str) -> str:
    """
    Prefer high-signal 10-K/10-Q regions (Business, Risk Factors, MD&A, Financial statements)
    before blind chunking of the entire filing. Falls back to the full text when extraction
    would drop too much material (unknown layout, short filing, etc.).
    """
    text = filing_text.strip()
    if not text:
        return text
    if len(text) < 18_000:
        return text

    window = max(settings.sec_filing_section_window_chars, 4000)
    patterns = [
        re.compile(r"(?i)\bitem\s+1[\.\)\:\s\-–]+\s*business\b"),
        re.compile(r"(?i)\bitem\s+1a[\.\)\:\s\-–]+\s*risk\s+factors\b"),
        re.compile(r"(?i)\bitem\s+1a\b"),
        re.compile(r"(?i)\bitem\s+7[\.\)\:\s\-–]+\s*management"),
        re.compile(r"(?i)\bitem\s+7\b"),
        re.compile(r"(?i)\bitem\s+7a\b"),
        re.compile(r"(?i)\bitem\s+8[\.\)\:\s\-–]+\s*financial"),
        re.compile(r"(?i)\bitem\s+8\b"),
        re.compile(r"(?i)\bmanagement'?s\s+discussion\s+and\s+analysis\b"),
        re.compile(r"(?i)\brisk\s+factors\b"),
    ]

    spans: list[tuple[int, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            start = max(0, match.start())
            end = min(len(text), start + window)
            spans.append((start, end))

    merged = _merge_spans(spans)
    if len(text) > 50_000 and merged:
        approx_cover = sum(end - start for start, end in merged)
        if approx_cover < int(0.35 * len(text)):
            supplement = 10_000
            for anchor in (len(text) // 6, len(text) // 2, (5 * len(text)) // 6):
                start = max(0, anchor - supplement // 2)
                end = min(len(text), start + supplement)
                spans.append((start, end))
            merged = _merge_spans(spans)

    extracted_parts: list[str] = []
    for start, end in merged:
        segment = text[start:end].strip()
        if segment:
            extracted_parts.append(segment)

    extracted = "\n\n".join(extracted_parts).strip()
    if len(extracted) < 12_000:
        return text

    max_chars = max(settings.sec_filing_chunk_source_max_chars, 50_000)
    if len(extracted) > max_chars:
        extracted = extracted[:max_chars].rsplit(" ", 1)[0].strip()
    return extracted


def _score_chunks(chunks: list[str], query: str, top_k: int = 4) -> list[str]:
    query_terms = _normalize_query_terms(query)
    if not query_terms:
        return chunks[:top_k]

    scored: list[tuple[int, str]] = []
    for chunk in chunks:
        scored.append((_lexical_score(chunk, query), chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = [chunk for score, chunk in scored if score > 0][:top_k]
    return top or chunks[:top_k]


def _strip_html(content: str) -> str:
    parser = _HTMLTextParser()
    parser.feed(content)
    text = parser.text()
    return re.sub(r"\s+", " ", text).strip()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = sqrt(sum(x * x for x in a))
    magnitude_b = sqrt(sum(y * y for y in b))
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def _format_usd(value: int | float) -> str:
    absolute = abs(float(value))
    if absolute >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f}B"
    if absolute >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value:,.0f}"


def _annual_usd_values(concept_payload: dict[str, Any]) -> list[dict[str, Any]]:
    usd_values = concept_payload.get("units", {}).get("USD", [])
    annual_values = [
        item
        for item in usd_values
        if item.get("fy")
        and item.get("val") is not None
        and item.get("form") in {"10-K", "10-K/A"}
        and item.get("fp") == "FY"
    ]

    by_year: dict[int, dict[str, Any]] = {}
    for item in annual_values:
        year = int(item["fy"])
        existing = by_year.get(year)
        if not existing or str(item.get("filed", "")) > str(existing.get("filed", "")):
            by_year[year] = item

    return [by_year[year] for year in sorted(by_year.keys(), reverse=True)]


def _combined_metric_values(gaap_facts: dict[str, Any], concept_names: tuple[str, ...], limit: int = 3) -> tuple[str, list[dict[str, Any]]]:
    by_year: dict[int, dict[str, Any]] = {}
    concepts_by_year: dict[int, str] = {}

    for concept_name in concept_names:
        concept_payload = gaap_facts.get(concept_name)
        if not concept_payload:
            continue
        for item in _annual_usd_values(concept_payload):
            year = int(item["fy"])
            existing = by_year.get(year)
            if not existing or str(item.get("filed", "")) > str(existing.get("filed", "")):
                by_year[year] = item
                concepts_by_year[year] = concept_name

    years = sorted(by_year.keys(), reverse=True)[:limit]
    concept_label = "/".join(dict.fromkeys(concepts_by_year[year] for year in years))
    return concept_label, [by_year[year] for year in years]


def _structured_facts_context(company: CompanyRecord, companyfacts: dict[str, Any]) -> str | None:
    gaap_facts = companyfacts.get("facts", {}).get("us-gaap", {})
    metric_lines: list[str] = []

    for label, concept_names in FACT_METRICS.items():
        concept_used, values = _combined_metric_values(gaap_facts, concept_names)
        if not values:
            continue

        formatted_values = ", ".join(f"FY{item['fy']}: {_format_usd(item['val'])}" for item in values)
        metric_lines.append(f"- {label} ({concept_used}, USD): {formatted_values}")

    if not metric_lines:
        return None

    return f"Structured SEC companyfacts for {company.title} ({company.ticker}):\n" + "\n".join(metric_lines)


async def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback:
        await progress_callback(message)


class SECService:
    def __init__(self) -> None:
        self._resolver = CompanyResolver()
        self._company_context_cache: TTLCache[SECCompanyData] = TTLCache(settings.sec_cache_ttl_seconds)
        self._built_context_cache: TTLCache[SECContextResult] = TTLCache(settings.sec_cache_ttl_seconds)
        self._submissions_cache: TTLCache[dict[str, Any]] = TTLCache(settings.sec_cache_ttl_seconds)
        self._filing_cache: TTLCache[str] = TTLCache(settings.sec_cache_ttl_seconds)
        self._companyfacts_cache: TTLCache[dict[str, Any]] = TTLCache(settings.sec_cache_ttl_seconds)
        self._background_embed_semaphore = asyncio.Semaphore(2)
        self._background_embed_inflight: set[str] = set()

    def resolve_company(self, query: str) -> CompanyResolution:
        return self._resolver.resolve(query)

    def cache_stats(self) -> CacheStats:
        return self._company_context_cache.stats()

    def _built_context_cache_key(self, query: str, company_data: list[SECCompanyData]) -> str:
        normalized_query = re.sub(r"\s+", " ", query.lower()).strip()
        source_versions = ",".join(
            f"{data.company.ticker}:{data.filing.get('accession', '')}:{data.filing.get('filing_date', '')}"
            for data in sorted(company_data, key=lambda item: item.company.ticker)
        )
        return f"sec-built-context:{source_versions}:{normalized_query}"

    async def build_context_for_companies(
        self,
        query: str,
        company_names: list[str],
        allow_partial: bool = False,
        progress_callback: ProgressCallback | None = None,
        precompute_embeddings: bool = False,
    ) -> SECContextResult:
        if not company_names:
            return SECContextResult(
                ok=False,
                reason="company_not_found",
                clarification="I need at least one company name to fetch SEC filings.",
            )

        resolved_companies: list[CompanyRecord] = []
        resolution_warning_parts: list[str] = []
        seen_tickers: set[str] = set()
        await _emit_progress(progress_callback, "Resolving SEC company names...")
        for raw_name in company_names:
            resolution = self.resolve_company(raw_name)
            if resolution.status == "not_found":
                clarification = f"I couldn't identify '{raw_name}' in SEC company data."
                if allow_partial:
                    resolution_warning_parts.append(f"- {clarification}")
                    continue
                return SECContextResult(
                    ok=False,
                    reason="company_not_found",
                    clarification=f"{clarification} Please provide a clearer company name or ticker.",
                )
            if resolution.status == "ambiguous":
                labels = ", ".join(f"{item.title} ({item.ticker})" for item in (resolution.candidates or []))
                clarification = f"I found multiple SEC matches for '{raw_name}': {labels}."
                if allow_partial:
                    resolution_warning_parts.append(f"- {clarification}")
                    continue
                return SECContextResult(
                    ok=False,
                    reason="company_ambiguous",
                    clarification=f"{clarification} Which one did you mean?",
                )
            assert resolution.company is not None
            if resolution.company.ticker in seen_tickers:
                continue
            seen_tickers.add(resolution.company.ticker)
            resolved_companies.append(resolution.company)

        if not resolved_companies:
            clarification = (
                "I couldn't identify a valid company from SEC data. "
                + (" ".join(resolution_warning_parts) if resolution_warning_parts else "Please share company names or tickers.")
            )
            return SECContextResult(
                ok=False,
                reason="company_not_found",
                clarification=clarification,
            )

        async with httpx.AsyncClient(timeout=45.0) as client:
            company_results = await asyncio.gather(
                *(
                    self._get_company_data(
                        client,
                        company,
                        progress_callback=progress_callback,
                        precompute_embeddings=precompute_embeddings,
                    )
                    for company in resolved_companies
                )
            )

        citations: list[Citation] = []
        context_parts: list[str] = []
        warning_parts: list[str] = [*resolution_warning_parts]
        cache_hit = False
        usable_company_data: list[SECCompanyData] = []
        error_results: list[SECContextResult] = []
        for company_result, company_cache_hit in company_results:
            cache_hit = cache_hit or company_cache_hit
            if isinstance(company_result, SECContextResult):
                error_results.append(company_result)
            else:
                usable_company_data.append(company_result)

        for error in error_results:
            if error.clarification:
                warning_parts.append(f"- {error.clarification}")

        if usable_company_data:
            built_cache_key = self._built_context_cache_key(query, usable_company_data)
            cached_context = self._built_context_cache.get(built_cache_key)
            if cached_context:
                await _emit_progress(progress_callback, "Using cached SEC context...")
                return replace(cached_context, cache_hit=True)

        citation_index = 1
        for company_result in usable_company_data:
            facts_context = company_result.facts_context
            if facts_context:
                citations.append(
                    Citation(
                        label=f"{company_result.company.title} SEC companyfacts [{citation_index}]",
                        url=company_result.facts_url,
                        snippet=facts_context[:220],
                    )
                )
                context_parts.append(f"[{citation_index}] {facts_context}")
                citation_index += 1

            company = company_result.company
            filing = company_result.filing
            filing_url = filing["url"]
            context_parts.append(f"Retrieved SEC filing excerpts for {company.title} ({company.ticker}):")
            await _emit_progress(progress_callback, f"Ranking SEC excerpts for {company.title}...")
            chosen_chunks = await self._retrieve_embedding_chunks(
                query,
                company_result.filing_chunks,
                company_result.filing_chunk_embeddings,
            )
            for chunk in chosen_chunks:
                snippet = chunk[:220].strip()
                citations.append(
                    Citation(
                        label=f"{company.title} {filing['form']} {filing['filing_date']} [{citation_index}]",
                        url=filing_url,
                        snippet=snippet,
                    )
                )
                context_parts.append(f"[{citation_index}] {chunk}")
                citation_index += 1

        if warning_parts:
            context_parts.append(
                "SEC retrieval limitations for requested companies:\n" + "\n".join(warning_parts)
            )

        if not citations:
            clarification = (
                "I could not find usable SEC filing data for the requested companies. "
                + (" ".join(warning_parts) if warning_parts else "Please try clearer company names or tickers.")
            )
            return SECContextResult(
                ok=False,
                reason="no_sec_context",
                clarification=clarification,
            )

        result = SECContextResult(
            ok=True,
            context="\n\n".join(context_parts),
            citations=citations,
            cache_hit=cache_hit,
        )
        if usable_company_data:
            self._built_context_cache.set(self._built_context_cache_key(query, usable_company_data), result)
        return result

    async def _get_company_data(
        self,
        client: httpx.AsyncClient,
        company: CompanyRecord,
        progress_callback: ProgressCallback | None = None,
        precompute_embeddings: bool = False,
    ) -> tuple[SECCompanyData | SECContextResult, bool]:
        cache_key = f"sec-company:{company.ticker}:{company.padded_cik}"
        cached_data = self._company_context_cache.get(cache_key)
        if cached_data:
            await _emit_progress(progress_callback, f"Using cached SEC filing data for {company.title}...")
            return cached_data, True

        await _emit_progress(progress_callback, f"Fetching SEC company facts for {company.title}...")
        facts_url = f"{SEC_DATA_BASE}/api/xbrl/companyfacts/CIK{company.padded_cik}.json"
        companyfacts = await self._get_companyfacts(client, company.padded_cik)
        facts_context = _structured_facts_context(company, companyfacts)

        await _emit_progress(progress_callback, f"Fetching SEC submissions for {company.title}...")
        submissions = await self._get_submissions(client, company.padded_cik)
        filing = self._pick_latest_target_filing(submissions)
        if not filing:
            return (
                SECContextResult(
                    ok=False,
                    reason="filing_not_found",
                    clarification=f"I couldn't find a recent 10-K or 10-Q for {company.title} ({company.ticker}).",
                ),
                False,
            )

        filing_url = filing["url"]
        await _emit_progress(progress_callback, f"Downloading latest {filing['form']} for {company.title}...")
        filing_text = await self._get_filing_text(client, filing_url)
        if not filing_text:
            return (
                SECContextResult(
                    ok=False,
                    reason="filing_empty",
                    clarification=f"I found the filing for {company.title}, but couldn't extract readable text. Please try again.",
                ),
                False,
            )

        await _emit_progress(progress_callback, f"Processing SEC filing text for {company.title}...")
        prioritized_text = _prioritized_filing_text_for_chunks(filing_text)
        chunks = _chunk_text(prioritized_text)
        chunk_embeddings = None
        if precompute_embeddings:
            await _emit_progress(progress_callback, f"Embedding SEC filing chunks for {company.title}...")
            try:
                chunk_embeddings = await self._embed_chunks(chunks)
                if len(chunk_embeddings) != len(chunks):
                    chunk_embeddings = None
            except Exception:
                chunk_embeddings = None
        company_data = SECCompanyData(
            company=company,
            facts_url=facts_url,
            facts_context=facts_context,
            filing=filing,
            filing_chunks=chunks,
            filing_chunk_embeddings=chunk_embeddings,
        )
        self._company_context_cache.set(cache_key, company_data)
        if not precompute_embeddings:
            self._schedule_background_chunk_embeddings(cache_key)
        return company_data, False

    def _schedule_background_chunk_embeddings(self, company_cache_key: str) -> None:
        if company_cache_key in self._background_embed_inflight:
            return
        self._background_embed_inflight.add(company_cache_key)

        async def runner() -> None:
            try:
                async with self._background_embed_semaphore:
                    cached = self._company_context_cache.get(company_cache_key)
                    if not isinstance(cached, SECCompanyData):
                        return
                    if cached.filing_chunk_embeddings is not None:
                        return
                    if not cached.filing_chunks:
                        return
                    try:
                        embeddings = await self._embed_chunks(cached.filing_chunks)
                    except Exception:
                        return
                    if len(embeddings) != len(cached.filing_chunks):
                        return
                    updated = replace(cached, filing_chunk_embeddings=embeddings)
                    self._company_context_cache.set(company_cache_key, updated)
            finally:
                self._background_embed_inflight.discard(company_cache_key)

        asyncio.create_task(runner())

    async def warm_common_companies(self, limit: int = 30, concurrency: int = 3) -> None:
        companies = COMMON_SP500_COMPANIES[:limit]
        semaphore = asyncio.Semaphore(max(concurrency, 1))

        async with httpx.AsyncClient(timeout=45.0) as client:
            async def warm_company(company_name: str) -> None:
                async with semaphore:
                    resolution = self.resolve_company(company_name)
                    if resolution.status != "matched" or not resolution.company:
                        return
                    try:
                        await self._get_company_data(
                            client,
                            resolution.company,
                            precompute_embeddings=False,
                        )
                    except Exception:
                        return

            await asyncio.gather(*(warm_company(company_name) for company_name in companies))

    async def _embed_chunks(self, chunks: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch_size = max(settings.rag_embedding_batch_size, 1)
        for start in range(0, len(chunks), batch_size):
            embeddings.extend(await embed_texts(chunks[start : start + batch_size]))
        return embeddings

    async def _retrieve_embedding_chunks(
        self,
        query: str,
        chunks: list[str],
        chunk_embeddings: list[list[float]] | None = None,
    ) -> list[str]:
        if not chunks:
            return []

        scored_candidates = sorted(
            ((_lexical_score(chunk, query), chunk) for chunk in chunks),
            key=lambda item: item[0],
            reverse=True,
        )
        positive_candidates = [chunk for score, chunk in scored_candidates if score > 0]
        candidates = (positive_candidates or chunks)[:MAX_RAG_CANDIDATES]

        try:
            query_embedding = (await embed_texts([query]))[0]
            if chunk_embeddings and len(chunk_embeddings) == len(chunks):
                embedding_by_chunk = dict(zip(chunks, chunk_embeddings))
                candidate_embeddings = [embedding_by_chunk[chunk] for chunk in candidates]
            else:
                candidate_embeddings = await embed_texts(candidates)
        except Exception:
            return _score_chunks(chunks, query, top_k=RAG_TOP_K_PER_COMPANY)

        if len(candidate_embeddings) != len(candidates):
            return _score_chunks(chunks, query, top_k=RAG_TOP_K_PER_COMPANY)

        ranked = sorted(
            (
                (_cosine_similarity(query_embedding, chunk_embedding), chunk)
                for chunk, chunk_embedding in zip(candidates, candidate_embeddings)
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        return [chunk for _, chunk in ranked[:RAG_TOP_K_PER_COMPANY]]

    async def build_context(self, query: str) -> SECContextResult:
        # Backward-compatible single-company helper if needed by callers.
        resolution = self.resolve_company(query)
        if resolution.status == "matched" and resolution.company:
            return await self.build_context_for_companies(query, [resolution.company.title])
        if resolution.status == "ambiguous":
            labels = ", ".join(f"{item.title} ({item.ticker})" for item in (resolution.candidates or []))
            return SECContextResult(
                ok=False,
                reason="company_ambiguous",
                clarification=f"I found multiple possible companies: {labels}. Which one did you mean?",
            )
        return SECContextResult(
            ok=False,
            reason="company_not_found",
            clarification="I couldn't identify the company. Please share a company name or ticker (for example, AAPL or TSLA).",
        )

    async def _get_companyfacts(self, client: httpx.AsyncClient, padded_cik: str) -> dict[str, Any]:
        cached_payload = self._companyfacts_cache.get(padded_cik)
        if cached_payload:
            return cached_payload
        url = f"{SEC_DATA_BASE}/api/xbrl/companyfacts/CIK{padded_cik}.json"
        response = await client.get(url, headers={"User-Agent": settings.sec_user_agent, "Accept": "application/json"})
        response.raise_for_status()
        payload = response.json()
        self._companyfacts_cache.set(padded_cik, payload)
        return payload

    async def _get_submissions(self, client: httpx.AsyncClient, padded_cik: str) -> dict[str, Any]:
        cached_payload = self._submissions_cache.get(padded_cik)
        if cached_payload:
            return cached_payload
        url = f"{SEC_DATA_BASE}/submissions/CIK{padded_cik}.json"
        response = await client.get(url, headers={"User-Agent": settings.sec_user_agent, "Accept": "application/json"})
        response.raise_for_status()
        payload = response.json()
        self._submissions_cache.set(padded_cik, payload)
        return payload

    async def _get_filing_text(self, client: httpx.AsyncClient, filing_url: str) -> str:
        cached_text = self._filing_cache.get(filing_url)
        if cached_text:
            return cached_text
        response = await client.get(filing_url, headers={"User-Agent": settings.sec_user_agent, "Accept": "text/html"})
        response.raise_for_status()
        text = _strip_html(response.text)
        self._filing_cache.set(filing_url, text)
        return text

    def _pick_latest_target_filing(self, submissions_payload: dict[str, Any]) -> dict[str, str] | None:
        recent = submissions_payload.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accession_numbers = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        filing_dates = recent.get("filingDate", [])
        cik = str(submissions_payload.get("cik", "")).lstrip("0")

        indexed_rows = list(zip(forms, accession_numbers, primary_docs, filing_dates))
        for desired_form in TARGET_FORMS:
            for form, accession, primary_doc, filing_date in indexed_rows:
                if form != desired_form:
                    continue
                accession_clean = accession.replace("-", "")
                filing_url = f"{SEC_BASE}/Archives/edgar/data/{cik}/{accession_clean}/{primary_doc}"
                return {
                    "form": form,
                    "accession": accession,
                    "filing_date": filing_date,
                    "url": filing_url,
                }
        return None
