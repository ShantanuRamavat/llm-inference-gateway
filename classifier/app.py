"""Classifier + embedding worker: DistilRoBERTa classifier and all-MiniLM-L6-v2 embedder behind
list-in/list-out endpoints, so the gateway can micro-batch in front of it.

Modes (WORKER_MODE):
  real  load MODEL_DIR (a fine-tuned DistilRoBERTa, e.g. the Inclination Score model) with
        transformers, and EMBED_MODEL with sentence-transformers. Needs requirements-model.txt.
  fake  no ML dependencies. Inference cost is simulated as FAKE_BASE_MS + FAKE_PER_ITEM_MS * batch,
        which is the shape of a real forward pass (big fixed cost, small per-item cost). Results are
        deterministic. Used by CI, load tests, and anyone without the model weights.
  auto  (default) real if the ML packages and MODEL_DIR are present, else fake.

The model runs one batch at a time (a lock), exactly like a single GPU: that serialisation is why
batching helps. Twenty requests of batch size 1 queue for twenty forward passes; one batch of twenty
takes one.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import time
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

MODE = os.environ.get("WORKER_MODE", "auto")
MODEL_DIR = os.environ.get("MODEL_DIR", "/models/inclination-distilroberta")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
FAKE_BASE_MS = float(os.environ.get("FAKE_BASE_MS", 20))
FAKE_PER_ITEM_MS = float(os.environ.get("FAKE_PER_ITEM_MS", 0.6))
MAX_BATCH = int(os.environ.get("WORKER_MAX_BATCH", 256))
TORCH_THREADS = int(os.environ.get("TORCH_THREADS") or 0)  # 0: PyTorch's default (one per physical core)
FAKE_LABELS = os.environ.get("FAKE_LABELS", "left,center,right").split(",")
EMBED_DIM = 384


class BatchIn(BaseModel):
    model: str | None = None
    inputs: list[str] = Field(min_length=1)


class FakeModels:
    mode = "fake"

    async def classify(self, texts: list[str]) -> list[dict[str, Any]]:
        await asyncio.sleep((FAKE_BASE_MS + FAKE_PER_ITEM_MS * len(texts)) / 1000)
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            raw = [h[i] + 1.0 for i in range(len(FAKE_LABELS))]
            total = sum(raw)
            scores = {label: round(v / total, 4) for label, v in zip(FAKE_LABELS, raw, strict=True)}
            label = max(scores, key=lambda k: scores[k])
            out.append({"label": label, "score": scores[label], "scores": scores})
        return out

    async def embed(self, texts: list[str]) -> list[list[float]]:
        await asyncio.sleep((FAKE_BASE_MS / 2 + FAKE_PER_ITEM_MS / 2 * len(texts)) / 1000)
        return [_trigram_embedding(t) for t in texts]


class RealModels:
    mode = "real"

    def __init__(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if TORCH_THREADS > 0:  # on a shared CPU, leave cores for whatever else runs there
            torch.set_num_threads(TORCH_THREADS)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.embedder = SentenceTransformer(EMBED_MODEL, device=self.device)

    def _classify_sync(self, texts: list[str]) -> list[dict[str, Any]]:
        with self.torch.inference_mode():
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
        out = []
        for row in probs:
            scores = {label: round(p, 4) for label, p in zip(self.labels, row, strict=True)}
            label = max(scores, key=lambda k: scores[k])
            out.append({"label": label, "score": scores[label], "scores": scores})
        return out

    async def classify(self, texts: list[str]) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._classify_sync, texts)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = await asyncio.to_thread(self.embedder.encode, texts, batch_size=len(texts), normalize_embeddings=True)
        return [v.tolist() for v in vecs]


def _load() -> FakeModels | RealModels:
    if MODE == "fake":
        return FakeModels()
    try:
        if MODE == "auto" and not os.path.isdir(MODEL_DIR):
            return FakeModels()
        return RealModels()
    except ImportError:
        if MODE == "real":
            raise
        return FakeModels()


def _trigram_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    vec = [0.0] * dim
    # Case and punctuation are dropped so trivial variants ("What is X?" / "what is x") match, roughly
    # like a real sentence encoder would; word order and wording still matter.
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    t = f"  {' '.join(words)}  "
    for i in range(len(t) - 2):
        h = int.from_bytes(hashlib.blake2b(t[i : i + 3].encode(), digest_size=4).digest(), "little")
        vec[h % dim] += 1.0 if (h >> 31) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def create_app() -> FastAPI:
    app = FastAPI(title="Classifier worker")
    models = _load()
    lock = asyncio.Lock()  # one forward pass at a time, like a single GPU
    stats = {"batches": 0, "items": 0, "busy_s": 0.0}

    async def run(fn: Any, texts: list[str]) -> list[Any]:
        results: list[Any] = []
        for i in range(0, len(texts), MAX_BATCH):  # oversized requests run as several passes
            chunk = texts[i : i + MAX_BATCH]
            async with lock:
                start = time.perf_counter()
                results.extend(await fn(chunk))
                stats["busy_s"] += time.perf_counter() - start
            stats["batches"] += 1
            stats["items"] += len(chunk)
        return results

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "mode": models.mode}

    @app.get("/stats")
    async def get_stats() -> dict[str, Any]:
        avg = stats["items"] / stats["batches"] if stats["batches"] else 0
        return {**stats, "avg_batch_size": round(avg, 2), "mode": models.mode}

    @app.post("/classify")
    async def classify(body: BatchIn) -> dict[str, Any]:
        return {"results": await run(models.classify, body.inputs)}

    @app.post("/embed")
    async def embed(body: BatchIn) -> dict[str, Any]:
        return {"embeddings": await run(models.embed, body.inputs), "dim": EMBED_DIM}

    return app


app = create_app()
