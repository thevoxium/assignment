from pydantic_settings import BaseSettings
# Its main purpose is to ensure that
#the data your application receives or produces
# is correct, structured, and predictable
# it is like a gatekeeper to make sure that data is 
# going around different calls is valid, and also
# parses it

class Settings(BaseSettings):
    openrouter_api_key: str
    openrouter_model: str = "anthropic/claude-3-haiku"
    openrouter_embedding_model: str = "google/gemini-embedding-2-preview"
    app_name: str = "Financial"
    sec_user_agent: str = "AssocioSECBot/0.1 (anshul@example.com)"
    chroma_persist_path: str = "chroma_db"
    rag_collection_name: str = "uploaded_documents"
    max_upload_bytes: int = 50 * 1024 * 1024
    rag_chunk_size: int = 1200
    # overlap between chunks so context is not lost
    # at the boundaries btw them
    rag_chunk_overlap: int = 150
    rag_top_k: int = 5
    rag_embedding_batch_size: int = 32
    # fetch extra candidates before reranking, topk * multiplier
    rag_candidate_multiplier: int = 4
    rag_max_distance: float = 0.85
    sec_cache_ttl_seconds: int = 3600
    # SEC filing text: max characters passed to chunking after section prioritization (safety cap).
    sec_filing_chunk_source_max_chars: int = 480_000
    # Max characters per detected section window when extracting 10-K/10-Q narrative regions.
    sec_filing_section_window_chars: int = 22_000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
