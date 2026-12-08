from __future__ import annotations

import re
from dataclasses import dataclass

from kinveil.audio.voice import UserTurn
from kinveil.vision.face import FaceStore, PresenceEngine

from .registry import Tool, ToolRegistry


@dataclass(frozen=True)
class _PendingEnrollment:
    visitor_id: str
    proposed_name: str | None


class IdentityToolService:
    """Expose guarded identity actions to the LLM for the current attributed speaker."""

    def __init__(
        self,
        presence: PresenceEngine,
        store: FaceStore,
        *,
        conversation_turn_threshold: int = 3,
    ) -> None:
        self.presence = presence
        self.store = store
        self.conversation_turn_threshold = conversation_turn_threshold
        self.registry = ToolRegistry()
        self._current_turn: UserTurn | None = None
        self._pending_enrollments: dict[str, _PendingEnrollment] = {}
        self._pending_names: dict[str, str] = {}
        self._promoted_session_keys: dict[str, str] = {}
        self._register_tools()

    def prepare_turn(self, turn: UserTurn) -> str | None:
        self._current_turn = turn
        visitor_id = _visitor_id(turn.subject_ref)
        if visitor_id is not None:
            try:
                visitor = self.store.record_transient_turn(
                    visitor_id, meaningful=_is_meaningful_turn(turn.text)
                )
            except KeyError:
                return None
            eligible = visitor.meaningful_turn_count >= self.conversation_turn_threshold
            return (
                "当前说话者是本机访客缓存中的临时身份，"
                "不能访问任何正式用户记忆。"
                f"临时称呼：{visitor.local_alias}；有效对话轮数："
                f"{visitor.meaningful_turn_count}；身份询问状态：{visitor.prompt_status}。"
                "如果对方明确要求你记住身份，或主动介绍了自己，可调用 "
                "request_identity_enrollment。"
                + (
                    "现在也已达到多轮真实对话阈值，"
                    "可以在自然节点调用该工具，"
                    "礼貌询问如何称呼以及是否保存本地身份。"
                    if eligible and visitor.prompt_status == "not_asked"
                    else ""
                )
                + (
                    "上一轮已经询问保存身份；"
                    "本轮必须依据对方明确的同意或拒绝调用 "
                    "confirm_identity_enrollment，不得自行推定同意。"
                    if visitor.prompt_status == "pending"
                    else ""
                )
                + (
                    "对方此前拒绝过，不要再次主动询问；"
                    "只有对方主动改口要求保存时才可重试。"
                    if visitor.prompt_status == "declined"
                    else ""
                )
            )
        if turn.person_id is not None and turn.identity_status == "confirmed":
            person = self.store.get_person(turn.person_id)
            if person.display_name is None:
                return (
                    "当前说话者是已保存但尚未命名的正式身份。"
                    "如果对方提供称呼，可调用 request_identity_name 先请求确认；"
                    "确认之前不得永久写入名字。"
                )
        return None

    def available_tool_names(self, turn: UserTurn) -> tuple[str, ...]:
        visitor_id = _visitor_id(turn.subject_ref)
        if visitor_id is not None:
            try:
                visitor = self.store.get_transient_visitor(visitor_id)
            except KeyError:
                return ()
            names = ["request_identity_enrollment"]
            if visitor.prompt_status == "pending":
                names.append("confirm_identity_enrollment")
            return tuple(names)
        if turn.person_id is not None and turn.identity_status == "confirmed":
            try:
                person = self.store.get_person(turn.person_id)
            except KeyError:
                return ()
            if person.display_name is None:
                names = ["request_identity_name"]
                if person.id in self._pending_names:
                    names.append("confirm_identity_name")
                return tuple(names)
        return ()

    def session_key(self, turn: UserTurn) -> str | None:
        if turn.person_id is not None and turn.identity_status == "confirmed":
            return self._promoted_session_keys.get(
                turn.person_id, f"person:{turn.person_id}"
            )
        if turn.subject_ref and turn.identity_status in {"transient", "partial"}:
            return turn.subject_ref
        return None

    def _register_tools(self) -> None:
        self.registry.register(
            Tool(
                "request_identity_enrollment",
                "请求当前临时访客明确确认："
                "是否在本机保存面部身份以便以后认出。"
                "此工具只创建确认请求，不会直接保存。",
                self._request_enrollment,
                {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "enum": [
                                "explicit_save_request",
                                "self_introduction",
                                "established_conversation",
                            ],
                        },
                        "proposed_name": {
                            "type": ["string", "null"],
                            "description": "对方主动提供的名字；没有则为 null。",
                        },
                    },
                    "required": ["reason"],
                    "additionalProperties": False,
                },
            )
        )
        self.registry.register(
            Tool(
                "confirm_identity_enrollment",
                "处理当前访客对上一轮身份保存询问的明确同意或拒绝。"
                "只有明确同意才会把临时访客提升为正式身份。",
                self._confirm_enrollment,
                {
                    "type": "object",
                    "properties": {
                        "confirmed": {"type": "boolean"},
                        "display_name": {"type": ["string", "null"]},
                    },
                    "required": ["confirmed"],
                    "additionalProperties": False,
                },
            )
        )
        self.registry.register(
            Tool(
                "request_identity_name",
                "为当前已保存但未命名的身份提出名字绑定确认，"
                "不会直接写入。",
                self._request_name,
                {
                    "type": "object",
                    "properties": {"proposed_name": {"type": "string"}},
                    "required": ["proposed_name"],
                    "additionalProperties": False,
                },
            )
        )
        self.registry.register(
            Tool(
                "confirm_identity_name",
                "依据当前说话者的明确答复，"
                "确认或取消上一轮名字绑定请求。",
                self._confirm_name,
                {
                    "type": "object",
                    "properties": {"confirmed": {"type": "boolean"}},
                    "required": ["confirmed"],
                    "additionalProperties": False,
                },
            )
        )

    def _request_enrollment(
        self, reason: str, proposed_name: str | None = None
    ) -> dict[str, str | None]:
        turn, visitor_id = self._require_transient_turn()
        visitor = self.store.get_transient_visitor(visitor_id)
        explicit = _has_save_intent(turn.text)
        introduced = _has_self_introduction(turn.text)
        established = visitor.meaningful_turn_count >= self.conversation_turn_threshold
        allowed = {
            "explicit_save_request": explicit,
            "self_introduction": introduced,
            "established_conversation": established,
        }.get(reason, False)
        if not allowed:
            raise ValueError("the current turn does not satisfy that enrollment trigger")
        if visitor.prompt_status == "declined" and not explicit:
            raise ValueError("this visitor declined earlier; do not ask again proactively")
        clean_name = proposed_name.strip() if proposed_name else None
        self._pending_enrollments[visitor_id] = _PendingEnrollment(
            visitor_id, clean_name or None
        )
        self.store.set_transient_prompt_status(visitor_id, "pending")
        if clean_name:
            prompt = (
                f"请直接确认：是否允许我只在这台设备上保存你的面部身份，"
                f"并把称呼“{clean_name}”绑定到该身份，以便下次认出你？"
            )
        else:
            prompt = (
                "请直接询问：我该怎么称呼你？"
                "你是否允许我只在这台设备上保存"
                "你的面部身份，以便下次认出你？"
            )
        return {"status": "confirmation_required", "prompt_instruction": prompt}

    def _confirm_enrollment(
        self, confirmed: bool, display_name: str | None = None
    ) -> dict[str, str | bool | None]:
        turn, visitor_id = self._require_transient_turn()
        visitor = self.store.get_transient_visitor(visitor_id)
        if visitor.prompt_status != "pending":
            raise ValueError("there is no pending identity enrollment request")
        if not confirmed:
            self.store.set_transient_prompt_status(visitor_id, "declined")
            self._pending_enrollments.pop(visitor_id, None)
            return {"saved": False, "status": "declined"}
        if not _is_explicit_affirmation(turn.text):
            raise ValueError("explicit affirmative consent was not detected in this turn")
        pending = self._pending_enrollments.get(visitor_id)
        clean_name = display_name.strip() if display_name else None
        if not clean_name and pending is not None:
            clean_name = pending.proposed_name
        person = self.presence.persist_visitor(
            visitor_id,
            biometric_consent=True,
            display_name=clean_name or None,
        )
        if turn.subject_ref:
            self._promoted_session_keys[person.id] = turn.subject_ref
        self._pending_enrollments.pop(visitor_id, None)
        return {"saved": True, "name": person.name, "person_id": person.id}

    def _request_name(self, proposed_name: str) -> dict[str, str]:
        turn = self._require_turn()
        if turn.person_id is None or turn.identity_status != "confirmed":
            raise ValueError("the current speaker is not a confirmed persistent identity")
        person = self.store.get_person(turn.person_id)
        if person.display_name is not None:
            raise ValueError("the current identity already has a confirmed name")
        clean_name = proposed_name.strip()
        if not clean_name:
            raise ValueError("proposed name cannot be empty")
        self._pending_names[person.id] = clean_name
        return {
            "status": "confirmation_required",
            "prompt_instruction": f"请确认：以后要我称呼你为“{clean_name}”吗？",
        }

    def _confirm_name(self, confirmed: bool) -> dict[str, str | bool]:
        turn = self._require_turn()
        if turn.person_id is None or turn.identity_status != "confirmed":
            raise ValueError("the current speaker is not a confirmed persistent identity")
        proposed_name = self._pending_names.get(turn.person_id)
        if proposed_name is None:
            raise ValueError("there is no pending name confirmation")
        if not confirmed:
            del self._pending_names[turn.person_id]
            return {"saved": False, "status": "declined"}
        if not _is_explicit_affirmation(turn.text):
            raise ValueError("explicit affirmative confirmation was not detected")
        person = self.presence.confirm_display_name(
            turn.person_id, proposed_name, confirmed=True
        )
        del self._pending_names[turn.person_id]
        return {"saved": True, "name": person.name}

    def _require_turn(self) -> UserTurn:
        if self._current_turn is None:
            raise RuntimeError("identity tool called outside a user turn")
        return self._current_turn

    def _require_transient_turn(self) -> tuple[UserTurn, str]:
        turn = self._require_turn()
        visitor_id = _visitor_id(turn.subject_ref)
        if visitor_id is None or turn.identity_status not in {"transient", "partial"}:
            raise ValueError("the current speaker is not an attributed transient visitor")
        return turn, visitor_id


def _visitor_id(subject_ref: str | None) -> str | None:
    prefix = "visitor:"
    return subject_ref[len(prefix) :] if subject_ref and subject_ref.startswith(prefix) else None


def _is_meaningful_turn(text: str) -> bool:
    normalized = re.sub(r"[\s，。！？,.!?、]", "", text)
    if normalized.lower() in {
        "嗯",
        "啊",
        "哦",
        "好",
        "好的",
        "你好",
        "谢谢",
        "ok",
        "okay",
    }:
        return False
    return len(normalized) >= 4


def _has_save_intent(text: str) -> bool:
    return bool(
        re.search(
            r"(记住我|记得我|保存.{0,6}(身份|人脸|面部)|录入.{0,6}(身份|人脸)|"
            r"下次.{0,8}(认出|认识|记得).{0,4}我)",
            text,
        )
    )


def _has_self_introduction(text: str) -> bool:
    return bool(
        re.search(
            r"(?:我叫|叫我|称呼我)\s*[^，。！？,.!?、]{1,24}"
            r"|我是(?!谁|什么|不是|否)[^，。！？,.!?、]{1,24}",
            text,
        )
    )


def _is_explicit_affirmation(text: str) -> bool:
    normalized = re.sub(r"[\s，。！？,.!?、]", "", text).lower()
    negative = ("不", "别", "不要", "不同意", "不愿意", "取消", "算了")
    if any(word in normalized for word in negative):
        return False
    return any(
        word in normalized
        for word in (
            "可以",
            "同意",
            "愿意",
            "确认",
            "保存吧",
            "记住吧",
            "好的",
            "是的",
            "yes",
            "ok",
        )
    )
