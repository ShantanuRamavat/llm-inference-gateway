"""Configuration: process settings from the environment, routing config from YAML."""

from __future__ import annotations

import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Process-level settings. Every field can be set as GATEWAY_<NAME> in the environment."""

    model_config = SettingsConfigDict(env_prefix="GATEWAY_", env_file=".env", extra="ignore")

    config_path: Path = Path("config/gateway.yaml")
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway"
    qdrant_url: str | None = "http://localhost:6333"
    admin_token: str = "change-me-admin-token"
    # Optional key created at startup if absent, so a fresh `docker compose up` is usable at once.
    bootstrap_api_key: str | None = None

    auth_cache_ttl_s: int = 60
    drain_timeout_s: float = 30.0
    usage_flush_interval_s: float = 1.0
    usage_batch_size: int = 200
    max_request_body_bytes: int = 4 * 1024 * 1024
    # Load shedding: while the replica's smoothed event-loop lag is above this, new /v1 requests get a
    # fast 503 + Retry-After instead of queueing behind a saturated CPU (0 turns shedding off). A healthy
    # replica runs at ~1 ms; saturated, each loop iteration takes 10-50 ms and a request needs dozens.
    shed_loop_lag_ms: float = 20.0

    log_level: str = "INFO"
    log_json: bool = True
    service_name: str = "llm-gateway"
    otlp_endpoint: str | None = Field(default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    # When false the gateway runs with in-memory key/usage stores (handy for local hacking and tests).
    use_postgres: bool = True


# ---------------------------------------------------------------------------------------------
# YAML routing config
# ---------------------------------------------------------------------------------------------

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(text: str, env: dict[str, str] | None = None) -> str:
    """Expand ${VAR} and ${VAR:-default} like a POSIX shell (empty counts as unset for :-)."""
    source = os.environ if env is None else env

    def repl(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = source.get(name)
        if value:
            return value
        return default if default is not None else ""

    return _ENV_PATTERN.sub(repl, text)


class BackendType(StrEnum):
    OPENAI = "openai"  # vLLM, Groq, OpenAI, the mock backend: anything speaking the OpenAI wire format
    OLLAMA = "ollama"
    CLASSIFIER = "classifier"


class ModelKind(StrEnum):
    CHAT = "chat"
    EMBEDDINGS = "embeddings"
    CLASSIFY = "classify"


class RoutingStrategy(StrEnum):
    PRIORITY = "priority"
    WEIGHTED = "weighted"
    LEAST_OUTSTANDING = "least_outstanding"


class Timeouts(BaseModel):
    connect_s: float = 2.0
    ttft_s: float = 30.0  # time to first token (or to the full response for non-streaming calls)
    total_s: float = 120.0


class Pricing(BaseModel):
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_per_1m + completion_tokens * self.output_per_1m) / 1_000_000


class BatchingConfig(BaseModel):
    enabled: bool = False
    max_batch_size: int = Field(default=32, ge=1)
    max_wait_ms: float = Field(default=5.0, ge=0)
    max_queue: int = Field(default=10_000, ge=1)
    max_concurrent_batches: int = Field(default=1, ge=1)


class BackendConfig(BaseModel):
    name: str
    type: BackendType
    base_url: str
    enabled: bool = True
    api_key_env: str | None = None
    health_path: str = "/health"
    max_concurrency: int = Field(default=64, ge=1)
    max_queue_wait_s: float = 5.0  # how long a request may wait for a concurrency slot
    timeouts: Timeouts = Timeouts()
    pricing: Pricing = Pricing()
    batching: BatchingConfig = BatchingConfig()

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class Target(BaseModel):
    backend: str
    model: str
    weight: int = Field(default=1, ge=1)


class ModelAlias(BaseModel):
    kind: ModelKind = ModelKind.CHAT
    strategy: RoutingStrategy = RoutingStrategy.PRIORITY
    targets: list[Target]


class RateLimitDefaults(BaseModel):
    requests_per_minute: int = 600
    tokens_per_minute: int = 200_000


class CacheConfig(BaseModel):
    exact_ttl_s: int = 3600
    semantic_enabled: bool = True
    semantic_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    semantic_ttl_s: int = 86_400
    semantic_embedding_model: str | None = None
    semantic_collection: str = "semantic_cache"


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1)
    base_backoff_ms: float = 50
    max_backoff_ms: float = 1000


class BreakerConfig(BaseModel):
    failure_threshold: int = Field(default=5, ge=1)
    window_s: float = 30
    cooldown_s: float = 15


class HealthCheckConfig(BaseModel):
    interval_s: float = 5
    timeout_s: float = 2
    unhealthy_after: int = 2


class Defaults(BaseModel):
    rate_limit: RateLimitDefaults = RateLimitDefaults()
    cache: CacheConfig = CacheConfig()
    retry: RetryConfig = RetryConfig()
    circuit_breaker: BreakerConfig = BreakerConfig()
    health_check: HealthCheckConfig = HealthCheckConfig()


class GatewayConfig(BaseModel):
    defaults: Defaults = Defaults()
    backends: list[BackendConfig] = []
    models: dict[str, ModelAlias] = {}

    @model_validator(mode="after")
    def _drop_disabled(self) -> GatewayConfig:
        """Remove disabled backends (and backends missing their API key), then targets pointing at them."""
        active: list[BackendConfig] = []
        for b in self.backends:
            if not b.enabled:
                continue
            if b.api_key_env and not b.api_key:
                continue
            active.append(b)
        names = {b.name for b in active}
        if len(names) != len(active):
            raise ValueError("backend names must be unique")
        self.backends = active
        models: dict[str, ModelAlias] = {}
        for alias, m in self.models.items():
            targets = [t for t in m.targets if t.backend in names]
            if targets:
                models[alias] = m.model_copy(update={"targets": targets})
        self.models = models
        return self

    def backend(self, name: str) -> BackendConfig:
        for b in self.backends:
            if b.name == name:
                return b
        raise KeyError(name)


def load_config(path: Path | str, env: dict[str, str] | None = None) -> GatewayConfig:
    raw = Path(path).read_text(encoding="utf-8")
    return parse_config(raw, env)


def parse_config(raw: str, env: dict[str, str] | None = None) -> GatewayConfig:
    data = yaml.safe_load(expand_env(raw, env)) or {}
    return GatewayConfig.model_validate(data)


CacheStatus = Literal["miss", "exact", "semantic", "bypass"]
