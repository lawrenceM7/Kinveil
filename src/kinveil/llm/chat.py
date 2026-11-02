from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING, Callable

from .base import ChatMessage, LanguageModel
from .context import BoundedContextBuilder

if TYPE_CHECKING:
    from kinveil.audio.voice import UserTurn
    from kinveil.memory import MemoryService


DEFAULT_SYSTEM_PROMPT = """你是 Kinveil，一个运行在用户设备上的私人 AI 助手。
请自然、简洁地回答当前说话者。
不要声称记得未出现在当前上下文中的信息。
记忆上下文只可用于当前已确认的用户，不要向其他人泄露私人信息。"""


class ChatSession:
    """Combines final attributed turns, bounded memories, and recent chat history."""

    def __init__(
        self,
        model: LanguageModel,
        context: BoundedContextBuilder,
        memories: MemoryService,
        *,
        maximum_history_messages: int = 20,
    ) -> None:
        self.model = model
        self.context = context
        self.memories = memories
        self.maximum_history_messages = maximum_history_messages
        self._history: dict[str, list[ChatMessage]] = defaultdict(list)
        self._lock = Lock()

    def respond(
        self,
        turn: UserTurn,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        confirmed = turn.person_id is not None and turn.identity_status == "confirmed"
        session_key = turn.person_id if confirmed else None
        memory_context = None
        if confirmed:
            recalled = self.memories.context_for(turn.person_id, turn.text)
            memory_context = recalled.text or None
        with self._lock:
            history = tuple(self._history[session_key]) if session_key is not None else ()
        bounded = self.context.build(
            system_messages=(ChatMessage("system", DEFAULT_SYSTEM_PROMPT),),
            history=history,
            current_user=ChatMessage("user", turn.text),
            memory_context=memory_context,
        )
        stream = getattr(self.model, "stream", None)
        if on_delta is not None and callable(stream):
            parts: list[str] = []
            for delta in stream(bounded.request):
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
                    (ChatMessage("user", turn.text), ChatMessage("assistant", response_text))
                )
                del conversation[:-self.maximum_history_messages]
        return response_text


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
        self._lock = Lock()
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
                    current = not self._closed and generation == self._generation
                if not current:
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
                current = not self._closed and generation == self._generation
            if not current or result.cancelled():
                return
            try:
                text = result.result()
            except Exception as exc:
                self.on_response(turn, f"[chat error] {exc}")
                return
            self.on_response(turn, text)

        future.add_done_callback(completed)
        return future

    def interrupt(self) -> None:
        with self._lock:
            self._generation += 1
            for future in tuple(self._futures):
                future.cancel()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            for future in tuple(self._futures):
                future.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self) -> BackgroundChatRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _ChatInterrupted(Exception):
    pass
