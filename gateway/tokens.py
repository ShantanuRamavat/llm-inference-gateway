"""Cheap token estimates for rate limiting before the upstream reports real counts.

A real tokenizer per model would be more exact, but the estimate only decides the *up-front* charge:
after the response, the limiter is settled with the backend's actual usage numbers.
"""

from __future__ import annotations

import math
from typing import Any

CHARS_PER_TOKEN = 4.0
PER_MESSAGE_OVERHEAD = 4  # role + separators in chat templates


def estimate_text(text: str) -> int:
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN)) if text else 0


def estimate_messages(messages: list[Any]) -> int:
    total = 3  # reply priming
    for m in messages:
        content = m.content if hasattr(m, "content") else m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        total += PER_MESSAGE_OVERHEAD + estimate_text(content or "")
    return total
