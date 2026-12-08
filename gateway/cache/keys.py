"""Cache keys and cacheability rules.

Two requests share a cache entry only if they would produce the same output from a deterministic
model: same alias, same messages and same output-affecting parameters. Fields that don't change
the output (stream, user, stream_options) are excluded, so a streamed and a non-streamed request
for the same prompt share one entry.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gateway.schemas import ChatCompletionRequest

KEY_VERSION = "v1"

# Fields that never affect the generated text.
_IGNORED_FIELDS = {"model", "messages", "stream", "stream_options", "user"}


def _normalize_content(content: Any) -> Any:
    if isinstance(content, str):
        # Trailing/leading whitespace and CRLF vs LF don't change meaning; inner whitespace might (code).
        return content.replace("\r\n", "\n").strip()
    if isinstance(content, list):
        return [_normalize_part(p) for p in content]
    return content


def _normalize_part(part: Any) -> Any:
    if isinstance(part, dict) and part.get("type") == "text":
        return {**part, "text": _normalize_content(part.get("text", ""))}
    return part


def normalized_messages(req: ChatCompletionRequest) -> list[dict[str, Any]]:
    out = []
    for m in req.messages:
        d = m.model_dump(exclude_none=True)
        d["content"] = _normalize_content(d.get("content"))
        out.append(d)
    return out


def output_params(req: ChatCompletionRequest) -> dict[str, Any]:
    """Every parameter that can change the output, with OpenAI defaults filled in."""
    params = {k: v for k, v in req.model_dump(exclude_none=True).items() if k not in _IGNORED_FIELDS}
    # max_tokens and max_completion_tokens mean the same thing; fold them together.
    budget = params.pop("max_completion_tokens", None) or params.pop("max_tokens", None)
    params.pop("max_tokens", None)
    if budget is not None:
        params["max_tokens"] = budget
    params.setdefault("temperature", 1.0)
    params.setdefault("top_p", 1.0)
    params.setdefault("n", 1)
    if isinstance(params.get("stop"), str):
        params["stop"] = [params["stop"]]
    return params


def _digest(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def exact_key(req: ChatCompletionRequest) -> str:
    payload = {"model": req.model, "messages": normalized_messages(req), "params": output_params(req)}
    return f"cache:exact:{KEY_VERSION}:{_digest(payload)}"


def params_fingerprint(req: ChatCompletionRequest) -> str:
    """Model + parameters, without the messages. A semantic hit must match this exactly."""
    return _digest({"model": req.model, "params": output_params(req)})


def semantic_text(req: ChatCompletionRequest) -> str:
    """The text whose meaning the semantic cache compares: the whole conversation, role-tagged."""
    lines = []
    for m in normalized_messages(req):
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        lines.append(f"{m['role']}: {content or ''}")
    return "\n".join(lines)


def is_cacheable(req: ChatCompletionRequest, cache_control: str | None) -> bool:
    """Only deterministic, single-choice requests without tools are cached."""
    if cache_control:
        directives = {d.strip().lower() for d in cache_control.split(",")}
        if directives & {"no-cache", "no-store"}:
            return False
    if req.temperature is None or req.temperature != 0:
        return False  # OpenAI's default temperature is 1, so an unset temperature is not deterministic
    if (req.n or 1) != 1:
        return False
    extra = req.model_extra or {}
    # Tool calls usually have side effects the app expects to re-run; logprobs differ per call.
    return not any(extra.get(f) for f in ("tools", "functions", "logprobs"))
