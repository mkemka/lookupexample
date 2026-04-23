"""Typed settings loaded from .env / environment."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the directory containing this file's parent-parent (app/config -> app -> root).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _abs(p: str | Path) -> str:
    """Resolve a path relative to the project root unless it's already absolute."""
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_log_level: str = "INFO"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "rag10k"
    qdrant_vector_size: int = 1024
    qdrant_distance: str = "Cosine"

    # llama.cpp
    llama_server_bin: str = "/usr/local/bin/llama-server"
    models_dir: str = "./data/models"

    # Gemma
    gemma_model_path: str = "./data/models/gemma-4-E2B-it-Q4_K_M.gguf"
    gemma_host: str = "127.0.0.1"
    gemma_port: int = 8091
    gemma_ctx_size: int = 8192
    gemma_n_gpu_layers: int = 999
    gemma_parallel: int = 2
    gemma_extra_flags: str = ""

    # Qwen embed
    qwen_embed_model_path: str = "./data/models/Qwen3-Embedding-0.6B-Q8_0.gguf"
    qwen_embed_host: str = "127.0.0.1"
    qwen_embed_port: int = 8092
    qwen_embed_ctx_size: int = 8192
    qwen_embed_n_gpu_layers: int = 999
    qwen_embed_pooling: str = "last"
    qwen_embed_batch: int = 512
    qwen_embed_query_instruction: str = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )

    # Reranker
    rerank_enabled: bool = False
    rerank_backend: str = "transformers"  # transformers | llama
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    rerank_host: str = "127.0.0.1"
    rerank_port: int = 8093
    rerank_top_n: int = 20
    rerank_final_k: int = 5

    # Ingest
    ingest_include_globs: str = "**/*.pdf,**/*.docx,**/*.txt,**/*.md,**/*.html,**/*.htm"
    ingest_exclude_globs: str = "**/.git/**,**/node_modules/**,**/__pycache__/**"
    ingest_chunk_size: int = 800
    ingest_chunk_overlap: int = 120
    ingest_batch_size: int = 64
    ingest_state_db: str = "./data/ingest_state.sqlite"

    # Retrieval / gen
    retrieval_top_k: int = 20
    final_context_k: int = 5
    answer_max_tokens: int = 512
    answer_temperature: float = 0.1
    context_token_budget: int = 6000
    prompt_system_path: str = "./app/prompts/rag_system.txt"
    prompt_user_path: str = "./app/prompts/rag_user.txt"

    # Misc
    data_dir: str = "./data"
    log_json: bool = True

    # derived helpers
    @property
    def include_globs(self) -> list[str]:
        return _csv(self.ingest_include_globs)

    @property
    def exclude_globs(self) -> list[str]:
        return _csv(self.ingest_exclude_globs)

    @property
    def gemma_base_url(self) -> str:
        return f"http://{self.gemma_host}:{self.gemma_port}"

    @property
    def qwen_embed_base_url(self) -> str:
        return f"http://{self.qwen_embed_host}:{self.qwen_embed_port}"

    @property
    def rerank_base_url(self) -> str:
        return f"http://{self.rerank_host}:{self.rerank_port}"

    def ensure_dirs(self) -> None:
        Path(self.models_dir).mkdir(parents=True, exist_ok=True)
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.ingest_state_db).parent.mkdir(parents=True, exist_ok=True)

    def resolve_paths(self) -> None:
        """Rewrite all relative file/dir paths to be absolute from the project root.
        Safe to call repeatedly; absolute paths are left untouched.
        """
        self.models_dir = _abs(self.models_dir)
        self.data_dir = _abs(self.data_dir)
        self.ingest_state_db = _abs(self.ingest_state_db)
        self.gemma_model_path = _abs(self.gemma_model_path)
        self.qwen_embed_model_path = _abs(self.qwen_embed_model_path)
        self.prompt_system_path = _abs(self.prompt_system_path)
        self.prompt_user_path = _abs(self.prompt_user_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.resolve_paths()
    s.ensure_dirs()
    return s
