from __future__ import annotations

import httpx

from gateway.backends.base import Backend
from gateway.backends.classifier import ClassifierBackend
from gateway.backends.ollama import OllamaBackend
from gateway.backends.openai_compat import OpenAICompatBackend
from gateway.config import BackendConfig, BackendType

_ADAPTERS: dict[BackendType, type[Backend]] = {
    BackendType.OPENAI: OpenAICompatBackend,
    BackendType.OLLAMA: OllamaBackend,
    BackendType.CLASSIFIER: ClassifierBackend,
}


def build_backend(cfg: BackendConfig, client: httpx.AsyncClient | None = None) -> Backend:
    return _ADAPTERS[cfg.type](cfg, client)


__all__ = ["Backend", "build_backend"]
