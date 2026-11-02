from kinveil.audio.stt import Transcript
from kinveil.audio.voice.active_speaker import ActiveSpeakerResult
from kinveil.audio.voice.av_session import (
    _PlaybackEchoGate,
    _is_attributed_user_segment,
)


def test_assistant_playback_segment_is_not_forwarded_to_asr():
    gate = _PlaybackEchoGate()

    gate.observe(
        speech_detected=True,
        assistant_speaking=True,
        user_confirmed=False,
    )
    gate.observe(
        speech_detected=False,
        assistant_speaking=False,
        user_confirmed=False,
    )

    assert not gate.should_forward_segment()


def test_visually_confirmed_user_interruption_is_forwarded():
    gate = _PlaybackEchoGate()
    gate.observe(
        speech_detected=True,
        assistant_speaking=True,
        user_confirmed=False,
    )
    gate.observe(
        speech_detected=True,
        assistant_speaking=False,
        user_confirmed=True,
    )

    assert gate.should_forward_segment()


def test_rejected_unattributed_transcript_does_not_become_a_user_turn():
    rejected = ActiveSpeakerResult(
        person_id=None,
        label="Unknown speaker",
        accepted=False,
        reason="no synchronized visible mouth",
        face_track_id=None,
        voice_track_id="voice-1",
        lip_score=0.009,
    )
    transcript = Transcript("Kinveil 自己的扬声器回音", "zh", 0.9)

    assert not _is_attributed_user_segment(rejected, transcript)


def test_accepted_visible_unknown_speaker_can_still_become_a_user_turn():
    accepted = ActiveSpeakerResult(
        person_id=None,
        label="Unknown speaker",
        accepted=True,
        reason="face and lip motion agree; voice remains transient",
        face_track_id="face-1",
        voice_track_id="voice-1",
        lip_score=0.03,
    )
    transcript = Transcript("这是真人说的话", "zh", 0.9)

    assert _is_attributed_user_segment(accepted, transcript)
