import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


# this file is used as a fallback to get the 
# name of the company from the query

# this file returns a free form string
# there are 3 possible outcomes:
# mathced - exactly one sec company found
# ambiguous - multiple sec companies found
# not_found - no reliable match found

# this file is needed bcoz the upstream chat UI, LLM produces
# human text, but the sec endpoints, need strict identifier
# this module increase the successfull sec retrieval
# reduces the user clarification loops
# tries to catch ambiguity early on
# also tries to prevent wrnong company fetches
# without it, the sec api will very frequently return 404


# some design choices here:
# deterministic first, fuzzy later
# avoids matching noise using stop words
# alias map (a good addition)
# multiple text forms handled using normalized and squashed
# also says the top 3 ambiguous output

# sec has a json file which has the ticket, and exact
# query that we need to search for that company for the api call
TICKERS_FILE = Path(__file__).parent.parent / "data" / "company_tickers.json"
# this is just to remove the legal name noise
COMMON_SUFFIXES = (
    "incorporated",
    "inc",
    "corp",
    "corporation",
    "co",
    "company",
    "limited",
    "ltd",
    "plc",
    "class a",
    "class b",
    "holdings",
    "holding",
    "group",
)
# this is a workaround for some of the companies
# that are called by different names legally
ALIAS_MAP = {
    "google": "alphabet",
    "googles": "alphabet",
    "facebook": "meta",
    "twitter": "x",
}
# this controls the type confidennce in the company name
MIN_FUZZY_CONFIDENCE = 0.86
# removes some common words from the query to not
# have the matching logic get confused
STOP_WORDS = {
    "what",
    "which",
    "who",
    "where",
    "when",
    "why",
    "how",
    "are",
    "is",
    "the",
    "a",
    "an",
    "from",
    "for",
    "about",
    "latest",
    "show",
    "give",
    "summarize",
    "summary",
    "filing",
    "filings",
    "sec",
    "report",
    "reports",
    "revenue",
    "performance",
    "risk",
    "factors",
    "form",
    "group",
    "india",
    "indian",
}


# this is one company row from the sec ticker file
# padded cik returns the 10digit CIK string
# which is required by the sec api call 
@dataclass
class CompanyRecord:
    title: str
    ticker: str
    cik: int
    normalized_title: str
    squashed_title: str

    @property
    def padded_cik(self) -> str:
        return f"{self.cik:010d}"


# just a list of company records, if multiple companies are found
@dataclass
class CompanyResolution:
    status: str
    query: str
    company: CompanyRecord | None = None
    candidates: list[CompanyRecord] | None = None


# lowercase, strip, remove punctuation, 
# remove multiple spaces, 
# drops the legal suffixes
# so apple inc and APPLE, INC are all the same
def normalize_text(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = cleaned.replace("'s", "")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = [w for w in cleaned.split(" ") if w]
    filtered_words = [w for w in words if w not in COMMON_SUFFIXES]
    return " ".join(filtered_words)

# removes spaces from the company name
def squash_text(text: str) -> str:
    return text.replace(" ", "")


# this function reads all the companies in the json
# builds a company record for each one
# computes the normalized title for each of them
def _load_records() -> list[CompanyRecord]:
    if not TICKERS_FILE.exists():
        raise FileNotFoundError(f"Missing SEC ticker file: {TICKERS_FILE}")

    data = json.loads(TICKERS_FILE.read_text(encoding="utf-8"))
    records: list[CompanyRecord] = []
    for row in data.values():
        title = row["title"]
        normalized_title = normalize_text(title)
        records.append(
            CompanyRecord(
                title=title,
                ticker=row["ticker"].upper(),
                cik=int(row["cik_str"]),
                normalized_title=normalized_title,
                squashed_title=squash_text(normalized_title),
            )
        )
    return records


class CompanyResolver:
    def __init__(self) -> None:
        # all the records
        # a map of ticker to record
        # a map of normalized title to record
        # no space title map
        self.records = _load_records()
        self.by_ticker = {record.ticker: record for record in self.records}
        self.by_title = {record.normalized_title: record for record in self.records}
        self.by_squashed = {record.squashed_title: record for record in self.records}

    #this runs in stages, from highest confidence to the lowest
    def resolve(self, query: str) -> CompanyResolution:
        normalized_query = normalize_text(query)
        squashed_query = squash_text(normalized_query)
        token_candidates = re.findall(r"\b[A-Z]{1,5}\b", query)
        token_candidates += [part.upper() for part in re.findall(r"\$([A-Za-z]{1,5})\b", query)]
        phrase_terms = [term for term in normalized_query.split() if term not in STOP_WORDS]
        phrase = " ".join(phrase_terms).strip()
        squashed_phrase = squash_text(phrase)

        for token in token_candidates:
            if token.lower() in STOP_WORDS:
                continue
            if token in self.by_ticker:
                return CompanyResolution(status="matched", query=query, company=self.by_ticker[token])
            # so if a token is found already, just return it

        alias_target = (
            ALIAS_MAP.get(normalized_query)
            or ALIAS_MAP.get(squashed_query)
            or ALIAS_MAP.get(phrase)
            or ALIAS_MAP.get(squashed_phrase)
        )
        # maybe check if the alias for the company is in the recors
        if alias_target:
            alias_key = normalize_text(alias_target)
            alias_record = self.by_title.get(alias_key)
            if alias_record:
                return CompanyResolution(status="matched", query=query, company=alias_record)

        direct_keys = [normalized_query, phrase]
        direct_squashed_keys = [squashed_query, squashed_phrase]
        for key in direct_keys:
            if key and key in self.by_title:
                return CompanyResolution(status="matched", query=query, company=self.by_title[key])
        for key in direct_squashed_keys:
            if key and key in self.by_squashed:
                return CompanyResolution(status="matched", query=query, company=self.by_squashed[key])

        partial_matches: list[CompanyRecord] = []
        for term in phrase_terms:
            if len(term) < 3:
                continue
            found = [record for record in self.records if term in record.normalized_title]
            if len(found) == 1:
                return CompanyResolution(status="matched", query=query, company=found[0])
            partial_matches.extend(found[:5])
        if partial_matches:
            deduped: list[CompanyRecord] = []
            seen = set()
            for rec in partial_matches:
                if rec.ticker in seen:
                    continue
                seen.add(rec.ticker)
                deduped.append(rec)
            if len(deduped) == 1:
                return CompanyResolution(status="matched", query=query, company=deduped[0])
            if deduped:
                return CompanyResolution(status="ambiguous", query=query, candidates=deduped[:3])

        # this is the final callback, if nothing above works
        fuzzy_scored: list[tuple[float, CompanyRecord]] = []
        fuzzy_queries = [q for q in [phrase, squashed_phrase, normalized_query, squashed_query] if q]
        for record in self.records:
            score = 0.0
            for candidate in fuzzy_queries:
                score_title = SequenceMatcher(None, candidate, record.normalized_title).ratio()
                score_squashed = SequenceMatcher(None, candidate, record.squashed_title).ratio()
                score = max(score, score_title, score_squashed)
            if score >= MIN_FUZZY_CONFIDENCE:
                fuzzy_scored.append((score, record))

        fuzzy_scored.sort(key=lambda item: item[0], reverse=True)
        if not fuzzy_scored:
            return CompanyResolution(status="not_found", query=query)

        top_score = fuzzy_scored[0][0]
        top_matches = [record for score, record in fuzzy_scored if top_score - score <= 0.03][:3]
        if len(top_matches) == 1:
            return CompanyResolution(status="matched", query=query, company=top_matches[0])
        return CompanyResolution(status="ambiguous", query=query, candidates=top_matches)
    # compares the query variants againt each record title
    # keeps the candidates above the threshold score
    # if one is a clear top match, return it
    # if there are several top scores, return ambiquous
    # if nothing is found, not found
    # this catches typos like microsfot -> microsoft
