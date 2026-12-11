from __future__ import annotations

import threading

from kinveil.audio.voice import UserTurn
from kinveil.llm import (
    BackgroundChatRunner,
    BoundedContextBuilder,
    ChatSession,
    ContextLimits,
    LLMResponse,
)
from kinveil.memory import MemoryContext
from kinveil.tools import Tool, ToolRegistry


class RecordingModel:
    def __init__(self) -> None:
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return LLMResponse("收到")


class RecordingMemories:
    def __init__(self) -> None:
        self.calls = []

    def context_for(self, requester_id, query):
        self.calls.append((requester_id, query))
        return MemoryContext((), "只属于这个人的记忆", 10, 100, False)


def _turn(
    *,
    person_id="person-a",
    identity_status="confirmed",
    text="你好",
    subject_ref=None,
):
    return UserTurn(
        person_id=person_id,
        label="Alice" if person_id else "Unknown speaker",
        text=text,
        started_at=1.0,
        ended_at=2.0,
        identity_status=identity_status,
        segment_count=1,
        language="zh",
        audio_duration=1.0,
        audio_rms=0.02,
        lip_score=0.03,
        attribution_reasons=("test",),
        subject_ref=subject_ref,
    )


def _session():
    model = RecordingModel()
    memories = RecordingMemories()
    context = BoundedContextBuilder(
        ContextLimits(
            maximum_context_tokens=1000,
            reserved_output_tokens=200,
            maximum_memory_tokens=200,
        )
    )
    return ChatSession(model, context, memories), model, memories


def test_confirmed_person_receives_own_memory_and_history() -> None:
    session, model, memories = _session()

    session.respond(_turn(text="第一句"))
    session.respond(_turn(text="第二句"))

    assert memories.calls == [("person-a", "第一句"), ("person-a", "第二句")]
    assert [message.content for message in model.requests[1].messages][-3:] == [
        "第一句",
        "收到",
        "第二句",
    ]


def test_confirmed_person_name_is_always_in_model_context() -> None:
    session, model, _memories = _session()

    session.respond(_turn(text="你知道我是谁吗"))

    system_context = "\n".join(
        message.content
        for message in model.requests[0].messages
        if message.role == "system"
    )
    assert "Alice" in system_context
    assert "当前说话者已确认" in system_context
    assert "不得声称不知道其称呼" in system_context


def test_unknown_person_context_forbids_personal_memory() -> None:
    session, model, _memories = _session()

    session.respond(_turn(person_id=None, identity_status="unknown"))

    assert any(
        "身份未确认" in message.content
        for message in model.requests[0].messages
        if message.role == "system"
    )


def test_unknown_speakers_receive_no_memory_or_retained_history() -> None:
    session, model, memories = _session()

    session.respond(_turn(person_id=None, identity_status="unknown", text="陌生人一"))
    session.respond(_turn(person_id=None, identity_status="unknown", text="陌生人二"))

    assert memories.calls == []
    assert "陌生人一" not in [message.content for message in model.requests[1].messages]


def test_transient_visitors_keep_isolated_session_history_without_memory() -> None:
    session, model, memories = _session()

    session.respond(
        _turn(
            person_id=None,
            identity_status="transient",
            subject_ref="visitor:a",
            text="A的第一句",
        )
    )
    session.respond(
        _turn(
            person_id=None,
            identity_status="transient",
            subject_ref="visitor:b",
            text="B的第一句",
        )
    )
    session.respond(
        _turn(
            person_id=None,
            identity_status="transient",
            subject_ref="visitor:a",
            text="A回来了",
        )
    )

    contents = [message.content for message in model.requests[2].messages]
    assert "A的第一句" in contents
    assert "B的第一句" not in contents
    assert memories.calls == []


def test_interrupted_background_reply_is_not_delivered() -> None:
    started = threading.Event()
    release = threading.Event()

    class BlockingModel(RecordingModel):
        def complete(self, request):
            self.requests.append(request)
            started.set()
            assert release.wait(1.0)
            return LLMResponse("不应该播放")

    _, _, memories = _session()
    model = BlockingModel()
    context = BoundedContextBuilder(
        ContextLimits(
            maximum_context_tokens=1000,
            reserved_output_tokens=200,
            maximum_memory_tokens=200,
        )
    )
    delivered = []
    runner = BackgroundChatRunner(
        ChatSession(model, context, memories),
        lambda turn, text: delivered.append((turn, text)),
    )
    runner.submit(_turn())
    assert started.wait(1.0)

    queued = runner.submit(_turn(text="This request is still queued."))
    runner.interrupt()
    assert queued.cancelled()
    release.set()
    runner.close(wait=True)

    assert delivered == []
    assert len(model.requests) == 1


def test_chat_session_executes_tool_and_returns_result_to_model() -> None:
    class ToolCallingModel(RecordingModel):
        def complete(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                return LLMResponse(
                    "",
                    (
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": '{"query":"weather"}',
                            },
                        },
                    ),
                )
            return LLMResponse("今天晴天")

    model = ToolCallingModel()
    memories = RecordingMemories()
    context = BoundedContextBuilder(
        ContextLimits(
            maximum_context_tokens=1000,
            reserved_output_tokens=200,
            maximum_memory_tokens=200,
        )
    )
    registry = ToolRegistry()
    registry.register(
        Tool(
            "lookup",
            "lookup",
            lambda query: {"query": query, "answer": "sunny"},
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    )
    session = ChatSession(model, context, memories, tools=registry)

    assert session.respond(_turn()) == "今天晴天"
    tool_message = model.requests[1].messages[-1]
    assert tool_message.role == "tool"
    assert tool_message.tool_call_id == "call-1"
    assert "sunny" in tool_message.content
