from types import SimpleNamespace

import numpy as np

from kinveil.audio.stt import Transcript
from kinveil.audio.voice import av_session
from kinveil.audio.voice.active_speaker import ActiveSpeakerResult, MouthMotion
from kinveil.audio.voice.av_session import (
    AudioVisualSessionRunner,
    _PlaybackEchoGate,
    _is_attributed_user_segment,
)
from kinveil.audio.voice.live import SpeechSegment


def test_assistant_playback_segment_is_not_forwarded_to_asr():
    gate = _PlaybackEchoGate()

    gate.observe(
        speech_detected=True,
        assistant_speaking=True,
    )
    gate.observe(
        speech_detected=False,
        assistant_speaking=False,
    )

    assert not gate.allows_audio(user_confirmed=False)


def test_visually_confirmed_user_interruption_is_forwarded():
    gate = _PlaybackEchoGate()
    gate.observe(
        speech_detected=True,
        assistant_speaking=True,
    )
    gate.observe(
        speech_detected=True,
        assistant_speaking=False,
    )

    assert gate.playback_overlap
    assert gate.allows_audio(user_confirmed=True)


def test_aec_capture_drops_unconfirmed_playback_and_recovers_for_the_next_speaker(monkeypatch):
    frames = ((True, True), (False, False), (False, True), (False, False))
    audio = np.ones((160, 1), dtype=np.float32)
    capture_state = SimpleNamespace(index=-1, speech_detected=False, playback=False)
    aec_frames = []

    class InputStream:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, size):
            capture_state.index += 1
            capture_state.playback, capture_state.speech_detected = frames[capture_state.index]
            if capture_state.index == len(frames) - 1:
                runner._stop.set()
            assert size == audio.size
            return audio, False

    class Segmenter:
        sample_rate = 1600

        @property
        def speech_detected(self):
            return capture_state.speech_detected

        def accept(self, _samples):
            if capture_state.index in (1, 3):
                start = 160 * (capture_state.index - 1)
                return (SpeechSegment(audio.reshape(-1), start, start + 160),)
            return ()

    def process_capture(samples, rate):
        aec_frames.append(rate)
        return samples

    monkeypatch.setattr(
        av_session, "_import_sounddevice", lambda: SimpleNamespace(InputStream=InputStream)
    )
    runner = AudioVisualSessionRunner(
        object(), object(), Segmenter(), object(),
        assistant_speaking=lambda: capture_state.playback,
        echo_canceller=SimpleNamespace(process_capture=process_capture),
    )
    queued = []
    monkeypatch.setattr(
        runner, "_queue_segment", lambda segment, _, **kwargs: queued.append((segment, kwargs))
    )

    runner._audio_loop()

    assert runner._events.empty()
    assert aec_frames == [1600] * 4
    assert [(segment.start_sample, options["playback_overlap"]) for segment, options in queued] == [
        (320, False),
    ]


def test_barge_in_ignores_mouth_movement_from_before_guarded_audio_started():
    interruptions = []
    runner = AudioVisualSessionRunner(
        object(), object(), SimpleNamespace(sample_rate=16_000), object(),
        assistant_speaking=lambda: True,
        on_user_speech_start=lambda: interruptions.append(True),
    )
    runner._active_speech_started_at = 2.0
    for at in (1.90, 1.92, 1.94, 1.96):
        runner.motion._history.append(MouthMotion("face", "person", "Alice", at, 0.04, True))

    runner._confirm_visible_user_speech(2.01)
    assert not interruptions

    for at in (2.02, 2.04, 2.06, 2.08):
        runner.motion._history.append(MouthMotion("face", "person", "Alice", at, 0.04, True))
    runner._confirm_visible_user_speech(2.10)
    runner._confirm_visible_user_speech(2.12)

    assert interruptions == [True]


def test_whisper_non_speech_markers_do_not_create_a_transcript():
    results = iter((Transcript("[INAUDIBLE] [BLANK_AUDIO]"), Transcript("Hello [noise] there.")))
    runner = AudioVisualSessionRunner(
        object(), object(), SimpleNamespace(sample_rate=16_000), object(),
        transcriber=SimpleNamespace(transcribe_samples=lambda *_: next(results)),
    )
    samples = np.zeros(16, dtype=np.float32)

    assert runner._transcribe_source(samples, 16_000) is None
    assert runner._transcribe_source(samples, 16_000) == Transcript("Hello there.")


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
