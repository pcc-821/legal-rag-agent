from typing import Literal
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


Provider = Literal['zhipu', 'siliconflow', 'deepseek']


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    zhipu_base_url: str = 'https://open.bigmodel.cn/api/paas/v4'
    zhipu_api_key: SecretStr = SecretStr('')
    deepseek_base_url: str = 'https://api.deepseek.com/v1'
    deepseek_api_key: SecretStr = SecretStr('')
    light_provider: Provider = 'zhipu'
    light_model: str = 'glm-4.7-flash'
    answer_provider: Provider | None = None
    answer_model: str = 'glm-4.7-flash'
    answer_thinking: bool = False
    judge_provider: Provider = 'siliconflow'
    judge_model: str = 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
    judge_temperature: float = Field(default=0, ge=0, le=1)
    audit_provider: Provider | None = None
    audit_model: str = ''
    audit_thinking_budget: int | None = Field(default=None, ge=128, le=32768)
    siliconflow_base_url: str = 'https://api.siliconflow.cn/v1'
    siliconflow_api_key: SecretStr = SecretStr('')
    siliconflow_strict_schema: bool = False
    siliconflow_embed_model: str = 'BAAI/bge-m3'
    enable_silicon_embed_fallback: bool = True
    primary_embed_provider: Literal['local', 'siliconflow'] = 'local'
    embed_dimensions: int = Field(1024, ge=256, le=4096)
    embed_query_instruction: str = ''
    ollama_url: str = 'http://localhost:11434'
    ollama_max_concurrency: int = Field(1, ge=1, le=16)
    ollama_queue_timeout: float = Field(180, gt=0, le=600)
    ollama_keep_alive: str = '15m'
    ollama_embed_model: str = 'bge-m3'
    ollama_embed_timeout: float = Field(30, gt=0, le=180)
    embed_cache_size: int = Field(512, ge=0, le=8192)
    enable_hyde_retrieval: bool = False
    hyde_provider: Provider | None = None
    hyde_model: str = ''
    hyde_timeout: float = Field(12, gt=0, le=30)
    hyde_cache_size: int = Field(512, ge=0, le=8192)
    enable_statute_reranker: bool = False
    reranker_model: str = 'Qwen/Qwen3-Reranker-4B'
    reranker_top_k: int = Field(36, ge=10, le=80)
    reranker_timeout: float = Field(10, gt=0, le=30)
    reranker_cache_size: int = Field(512, ge=0, le=8192)
    enable_unified_triage: bool = False
    enable_advisory_report: bool = False
    enable_case_enrichment: bool = False
    enable_legal_calculator: bool = False
    advisory_provider: Provider | None = None
    advisory_model: str = ''
    advisory_timeout: float = Field(90, gt=0, le=180)
    ollama_extract_model: str = 'qwen3:8b'
    ollama_fallback_model: str = ''
    ollama_fallback_timeout: float = Field(90, gt=0, le=180)
    ollama_review_model: str = ''
    zhipu_cooldown_seconds: float = Field(60, gt=0, le=600)
    knowledge_dsn: SecretStr = SecretStr('postgresql://legal:legal_dev@127.0.0.1:5433/legal')
    checkpoint_dsn: SecretStr = SecretStr('postgresql://legal:legal_dev@127.0.0.1:5433/legal_checkpoints')
    neo4j_uri: str = 'bolt://127.0.0.1:7687'
    neo4j_database: str = 'neo4j'
    neo4j_read_user: str = ''
    neo4j_read_password: SecretStr = SecretStr('')
    neo4j_write_user: str = 'neo4j'
    neo4j_write_password: SecretStr = SecretStr('')
    api_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    bm25_index_dir: Path = Path('data/.cache/bm25')

    max_rounds: int = Field(3, ge=1, le=3)
    max_clarifications: int = Field(2, ge=0, le=2)
    source_freshness_days: int = Field(0, ge=0)
    model_timeout: float = Field(40, gt=0, le=90)
    judge_timeout: float = Field(60, gt=0, le=180)
    judge_thinking_budget: int | None = Field(default=None, ge=128, le=32768)
    graph_timeout: float = Field(2, gt=0, le=10)
