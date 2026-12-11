from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

_SURROGATE = re.compile(r"[\ud800-\udfff]")


def normalize_unicode(text: str) -> str:
    """Combine UTF-16 pairs and replace unmatched surrogates for UTF-8 transport."""
    if _SURROGATE.search(text) is None:
        return text
    return text.encode("utf-16-le", errors="surrogatepass").decode("utf-16-le", errors="replace")


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: Sequence[dict[str, Any]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", normalize_unicode(self.content))


@dataclass(frozen=True)
class LLMRequest:
    messages: Sequence[ChatMessage]
    tools: Sequence[dict[str, Any]] = field(default_factory=tuple)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: Sequence[dict[str, Any]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", normalize_unicode(self.text))


class LanguageModel(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...
