from pydantic import BaseModel
from typing import Literal

# so this file is like a contract between 
#frontend and the backend, it defines the exact
# shape of the request/resonse that different 
# endpoints of fastapi will accept and return
# it creates typed data models using pydantic
# enforces the runtime validation of the incoming
# and outgoing api data
# why do we need this?
# safety - invalid payloads are rejected
# consistency - all endpoints predictable json structure
# dev - autocomplete, type hints.
# future - can add fields with defaults, optionals

# this represents one single chat turn, 
# can be the user query, or the LLM response
# role can only be user, assistant, or system
# no other roles are allowed
class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


# this is the format for the payload of the 
# api/chat endpoint, messages is required
# session id is optional and is used to scope the 
# document retrieval
# web search is also optional and defaults to false
class ChatRequest(BaseModel):
    messages: list[Message]
    session_id: str | None = None
    web_search_enabled: bool = False


# we have citations of the sources too
# type is the source, sec or rag
# url defaults to empty string, support sources without url, like rag chunk
class CitationPayload(BaseModel):
    type: Literal["SEC", "RAG"]
    label: str
    url: str = ""
    snippet: str


# just the format of one uploaded document
# after indexing, chunking, ingestion, etc
class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int


# this is just a wrapper for the list of documents
# from above, used when multiple files are uploaded at once
class DocumentBatchUploadResponse(BaseModel):
    documents: list[DocumentUploadResponse]


# this is wrapper for listing endpoint, GET /api/documents
class DocumentListResponse(BaseModel):
    documents: list[DocumentUploadResponse]
