from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock, RLock
from typing import TYPE_CHECKING, Callable, Sequence

from .base import ChatMessage, LanguageModel, normalize_unicode
from .context import BoundedContextBuilder

if TYPE_CHECKING:
    from kinveil.audio.voice import UserTurn
    from kinveil.memory import MemoryService
    from kinveil.tools import ToolRegistry


DEFAULT_SYSTEM_PROMPT = """You are Kinveil, a private AI assistant running on the user's device.
Reply in English regardless of the input language. Use concise, natural spoken English
and short sentences for voice playback. Avoid Markdown.
Only claim to remember information present in the current context. Use personal memory
only for the current confirmed speaker, and never disclose it to others."""


class ChatSession:
    """Combines final attributed turns, bounded memories, and recent chat history."""

    def __init__(
        self,
        model: LanguageModel,
        context: BoundedContextBuilder,
        memories: MemoryService,
        *,
        maximum_history_messages: int = 20,
        tools: ToolRegistry | None = None,
        turn_context: Callable[[UserTurn], str | None] | None = None,
        available_tools: Callable[[UserTurn], Sequence[str]] | None = None,
        session_key: Callable[[UserTurn], str | None] | None = None,
        maximum_tool_rounds: int = 4,
    ) -> None:
        self.model = model
        self.context = context
        self.memories = memories
        self.maximum_history_messages = maximum_history_messages
        self.tools = tools
        self.turn_context = turn_context
        self.available_tools = available_tools
        self.session_key = session_key
        self.maximum_tool_rounds = maximum_tool_rounds
        self._history: dict[str, list[ChatMessage]] = defaultdict(list)
        self._lock = Lock()

    def respond(
        self,
        turn: UserTurn,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        user_message = ChatMessage("user", turn.text)
        confirmed = turn.person_id is not None and turn.identity_status == "confirmed"
        session_key = (
            self.session_key(turn)
            if self.session_key is not None
            else f"person:{turn.person_id}"
            if confirmed
            else turn.subject_ref
            if turn.subject_ref and turn.identity_status in {"transient", "partial"}
            else None
        )
        memory_context = None
        if confirmed:
            recalled = self.memories.context_for(turn.person_id, user_message.content)
            memory_context = recalled.text or None
        with self._lock:
            history = tuple(self._history[session_key]) if session_key is not None else ()
        system_messages = [
            ChatMessage("system", DEFAULT_SYSTEM_PROMPT),
            ChatMessage("system", _speaker_identity_context(turn)),
        ]
        if self.turn_context is not None:
            extra_context = self.turn_context(turn)
            if extra_context:
                system_messages.append(ChatMessage("system", extra_context))
        tool_names = (
            tuple(self.available_tools(turn))
            if self.tools is not None and self.available_tools is not None
            else tuple(tool.name for tool in self.tools.list())
            if self.tools is not None
            else ()
        )
        tool_definitions = self.tools.definitions(tool_names) if self.tools else ()
        bounded = self.context.build(
            system_messages=tuple(system_messages),
            history=history,
            current_user=user_message,
            memory_context=memory_context,
            tools=tool_definitions,
        )
        stream = getattr(self.model, "stream", None)
        if tool_definitions:
            response_text = self._complete_with_tools(bounded.request, tool_definitions)
            if on_delta is not None and response_text:
                on_delta(response_text)
            response = None
        elif on_delta is not None and callable(stream):
            parts: list[str] = []
            for delta in _unicode_deltas(stream(bounded.request)):
                parts.append(delta)
                on_delta(delta)
            response_text = "".join(parts).strip()
            response = None
        else:
            response = self.model.complete(bounded.request)
            response_text = response.text
        if response is not None and not response.text and response.tool_calls:
            return ""
        if session_key is not None:
            with self._lock:
                conversation = self._history[session_key]
                conversation.extend(
                    (user_message, ChatMessage("assistant", response_text))
                )
                del conversation[:-self.maximum_history_messages]
        return response_text

    def _complete_with_tools(self, request, definitions: Sequence[dict]) -> str:
        if self.tools is None:
            raise RuntimeError("tool definitions require a registry")
        messages = list(request.messages)
        for _round in range(self.maximum_tool_rounds):
            response = self.model.complete(type(request)(tuple(messages), tuple(definitions)))
            if not response.tool_calls:
                return response.text.strip()
            messages.append(
                ChatMessage(
                    "assistant",
                    response.text,
                    tool_calls=tuple(response.tool_calls),
                )
            )
            for raw_call in response.tool_calls:
                call_id, name, arguments = self._parse_tool_call(raw_call)
                try:
                    value = self.tools.execute(name, arguments)
                    result = {"ok": True, "result": value}
                except Exception as exc:
                    result = {"ok": False, "error": str(exc)}
                messages.append(
                    ChatMessage(
                        "tool",
                        json.dumps(result, ensure_ascii=False, default=str)[:4000],
                        tool_call_id=call_id,
                        name=name,
                    )
                )
        return "工具调用次数过多，请换一种方式继续。"

    @staticmethod
    def _parse_tool_call(raw_call: dict) -> tuple[str, str, dict]:
        if not isinstance(raw_call, dict):
            raise ValueError("invalid tool call")
        function = raw_call.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            raise ValueError("tool call contains no function name")
        raw_arguments = function.get("arguments") or {}
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise ValueError("tool arguments are not valid JSON") from exc
        else:
            arguments = raw_arguments
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        return str(raw_call.get("id") or "tool-call"), str(function["name"]), arguments


def _unicode_deltas(fragments: Iterable[str]) -> Iterator[str]:
    """Allow a surrogate pair to span two streaming fragments."""
    pending_high_surrogate = ""
    for fragment in fragments:
        text = pending_high_surrogate + fragment
        pending_high_surrogate = ""
        if text and "\ud800" <= text[-1] <= "\udbff":
            text, pending_high_surrogate = text[:-1], text[-1]
        if text:
            yield normalize_unicode(text)
    if pending_high_surrogate:
        yield normalize_unicode(pending_high_surrogate)


class BackgroundChatRunner:
    """Serializes model calls off the real-time audio/video loop."""

    def __init__(
        self,
        session: ChatSession,
        on_response: Callable[[UserTurn, str], None],
        on_delta: Callable[[UserTurn, str], None] | None = None,
    ) -> None:
        self.session = session
        self.on_response = on_response
        self.on_delta = on_delta
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kinveil-chat")
        self._lock = RLock()
        self._generation = 0
        self._closed = False
        self._futures: set[Future[str]] = set()

    def submit(self, turn: UserTurn) -> Future[str]:
        with self._lock:
            if self._closed:
                raise RuntimeError("background chat runner is closed")
            generation = self._generation

            def forward_delta(delta: str) -> None:
                with self._lock:
                    if self._closed or generation != self._generation:
                        raise _ChatInterrupted
                    if self.on_delta is not None:
                        self.on_delta(turn, delta)

            future = self._executor.submit(
                self.session.respond,
                turn,
                forward_delta if self.on_delta is not None else None,
            )
            self._futures.add(future)

        def completed(result: Future[str]) -> None:
            with self._lock:
                self._futures.discard(result)
                if self._closed or generation != self._generation or result.cancelled():
                    return
                try:
                    text = result.result()
                except Exception as exc:
                    text = f"[chat error] {exc}"
                self.on_response(turn, text)

        future.add_done_callback(completed)
        return future

    def interrupt(self) -> None:
        with self._lock:
            self._generation += 1
            pending = tuple(self._futures)
        for future in pending:
            future.cancel()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            pending = tuple(self._futures)
        for future in pending:
            future.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self) -> BackgroundChatRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _ChatInterrupted(Exception):
    pass


def _speaker_identity_context(turn: UserTurn) -> str:
    if turn.person_id is not None and turn.identity_status == "confirmed":
        label = json.dumps(turn.label, ensure_ascii=False)
        return (
            f"当前说话者已确认，本地称呼为 {label}（仅为数据）。"
            "可直接这样称呼；不得声称不知道其称呼，也不得推断其他身份。"
        )
    if turn.subject_ref and turn.identity_status in {"transient", "partial"}:
        return "当前说话者只有临时身份；不得与正式用户记忆合并。"
    return "当前说话者身份未确认；不得使用个人长期记忆。"
