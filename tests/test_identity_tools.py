from pathlib import Path

import numpy as np
import pytest

from kinveil.audio.voice import UserTurn
from kinveil.tools import IdentityToolService
from kinveil.vision.face import (
    DetectedFace,
    FaceBox,
    FaceStore,
    PresenceEngine,
    PresencePermissions,
)


class OneFaceBackend:
    def detect_and_embed(self, _frame):
        return (
            DetectedFace(
                FaceBox(0, 0, 120, 120),
                np.asarray((1.0, 0.0), dtype=np.float32),
                0.99,
            ),
        )


def turn(subject_ref: str, text: str) -> UserTurn:
    return UserTurn(
        person_id=None,
        label="Visitor A",
        text=text,
        started_at=1.0,
        ended_at=2.0,
        identity_status="transient",
        segment_count=1,
        language="zh",
        audio_duration=1.0,
        audio_rms=0.02,
        lip_score=0.03,
        attribution_reasons=("test",),
        subject_ref=subject_ref,
    )


def setup_service(tmp_path: Path):
    store = FaceStore(tmp_path / "faces.db")
    engine = PresenceEngine(
        OneFaceBackend(),
        store,
        PresencePermissions(True, True),
    )
    snapshot = engine.process_frame(np.zeros((1, 1, 3)), observed_at=1.0)[0]
    return IdentityToolService(engine, store), store, snapshot


def test_established_conversation_requires_confirmation_before_promotion(
    tmp_path: Path,
) -> None:
    service, store, snapshot = setup_service(tmp_path)
    for text in ("我们聊聊电影", "我最近看了新片", "你觉得结局如何"):
        service.prepare_turn(turn(snapshot.subject_ref, text))

    requested = service.registry.execute(
        "request_identity_enrollment", {"reason": "established_conversation"}
    )

    assert requested["status"] == "confirmation_required"
    assert store.list_people() == ()

    service.prepare_turn(turn(snapshot.subject_ref, "可以，我同意保存"))
    saved = service.registry.execute(
        "confirm_identity_enrollment", {"confirmed": True, "display_name": "小王"}
    )

    assert saved["saved"] is True
    assert store.list_people()[0].display_name == "小王"
    assert store.list_transient_visitors() == ()


def test_declined_visitor_is_not_saved(tmp_path: Path) -> None:
    service, store, snapshot = setup_service(tmp_path)
    service.prepare_turn(turn(snapshot.subject_ref, "我叫小王"))
    service.registry.execute(
        "request_identity_enrollment",
        {"reason": "self_introduction", "proposed_name": "小王"},
    )
    service.prepare_turn(turn(snapshot.subject_ref, "不用保存"))

    result = service.registry.execute(
        "confirm_identity_enrollment", {"confirmed": False}
    )

    assert result["saved"] is False
    assert store.list_people() == ()
    visitor_id = snapshot.subject_ref.removeprefix("visitor:")
    assert store.get_transient_visitor(visitor_id).prompt_status == "declined"


def test_identity_question_is_not_treated_as_self_introduction(tmp_path: Path) -> None:
    service, _store, snapshot = setup_service(tmp_path)
    service.prepare_turn(turn(snapshot.subject_ref, "你知道我是谁吗"))

    with pytest.raises(ValueError, match="does not satisfy"):
        service.registry.execute(
            "request_identity_enrollment",
            {"reason": "self_introduction", "proposed_name": None},
        )
