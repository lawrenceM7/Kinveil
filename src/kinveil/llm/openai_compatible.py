from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

from .base import LLMRequest, LLMResponse, normalize_unicode
from .config import ChatModelConfig


class ChatConnectionError(RuntimeError):
    pass


class OpenAICompatibleLanguageModel:
    """Small provider-neutral client for OpenAI-compatible chat endpoints."""

    def __init__(self, config: ChatModelConfig, api_key: str) -> None:
        if not api_key.strip():
            raise ValueError("API key cannot be empty")
        self.config = config
        self._api_key = api_key.strip()

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._payload(request, stream=False)
        http_request = self._request(payload, accept="application/json")
        try:
            with urllib.request.urlopen(
                http_request, timeout=self.config.timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ChatConnectionError(f"chat service returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ChatConnectionError("could not reach the chat service") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ChatConnectionError("chat service returned an invalid response") from exc
        try:
            message = body["choices"][0]["message"]
            text = message.get("content") or ""
            tool_calls = tuple(message.get("tool_calls") or ())
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatConnectionError("chat service response contained no message") from exc
        return LLMResponse(str(text).strip(), tool_calls)

    def stream(self, request: LLMRequest) -> Iterator[str]:
        """Yield OpenAI-compatible SSE text deltas as soon as they arrive."""
        if request.tools:
            yield self.complete(request).text
            return
        http_request = self._request(
            self._payload(request, stream=True), accept="text/event-stream"
        )
        try:
            with urllib.request.urlopen(
                http_request, timeout=self.config.timeout_seconds
            ) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    event = json.loads(data)
                    delta = event.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield str(content)
        except urllib.error.HTTPError as exc:
            raise ChatConnectionError(f"chat service returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ChatConnectionError("could not reach the chat service") from exc
        except (UnicodeDecodeError, json.JSONDecodeError, IndexError, TypeError) as exc:
            raise ChatConnectionError("chat service returned an invalid stream") from exc

    def _payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [self._message_payload(message) for message in request.messages],
            "stream": stream,
            "max_tokens": self.config.maximum_output_tokens,
            "temperature": self.config.temperature,
        }
        if request.tools:
            payload["tools"] = list(request.tools)
        return payload

    @staticmethod
    def _message_payload(message: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
        if message.tool_call_id:
            payload["tool_call_id"] = message.tool_call_id
        if message.name:
            payload["name"] = message.name
        if message.tool_calls:
            payload["tool_calls"] = list(message.tool_calls)
        return payload

    def _request(self, payload: dict[str, Any], *, accept: str) -> urllib.request.Request:
        body = normalize_unicode(json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        return urllib.request.Request(
            _chat_completions_url(self.config.base_url),
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": accept,
            },
            method="POST",
        )


def _chat_completions_url(base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    if root.endswith("/chat/completions"):
        return root
    return f"{root}/chat/completions"
