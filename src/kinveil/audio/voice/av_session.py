from __future__ import annotations

import queue
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic

import numpy as np

from kinveil.audio.stt import AudioTranscriber, Transcript
from kinveil.audio.aec import EchoCanceller
from kinveil.ui import KinveilSessionView
from kinveil.vision.face import PresenceEngine, TrackSnapshot

from .active_speaker import (
    ActiveSpeakerResult,
    AudioVisualSpeakerResolver,
    MouthMotionAnalyzer,
)
from .engine import VoiceIdentityEngine
from .live import SpeechSegment, VoiceSegmenter, _import_sounddevice, _segment_quality
from .models import SpeakerTrackSnapshot
from .overlap import OverlapDetection, OverlapDetector
from .separation import SpeechSeparator
from .streaming import (
    RollingSpeechBuffer,
    RollingSpeechWindow,
    StreamingPreviewProcessor,
    StreamingTranscriptUpdate,
    TranscriptPhase,
)
from .turns import MultiSpeakerTurnStateMachine, UserTurn

_NON_SPEECH_MARKERS = re.compile(
    r"\[\s*(?:blank[ _-]+audio|inaudible|unintelligible|no[ _-]+speech|silence|noise|music)\s*\]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _VoiceObservation:
    voice: SpeakerTrackSnapshot
    transcript: Transcript | None = None


@dataclass(frozen=True)
class _VoiceEvent:
    voices: tuple[_VoiceObservation, ...]
    started_at: float
    ended_at: float
    overlap: OverlapDetection
    utterance_id: int = 0
    playback_overlap: bool = False

    @property
    def voice(self) -> SpeakerTrackSnapshot | None:
        return self.voices[0].voice if self.voices else None


@dataclass(frozen=True)
class _QueuedSpeechSegment:
    samples: np.ndarray
    started_at: float
    ended_at: float
    utterance_id: int = 0
    playback_overlap: bool = False


class _PlaybackEchoGate:
    """Drop VAD segments caused by playback unless visible user speech interrupts it."""

    def __init__(self) -> None:
        self.playback_overlap = False

    def observe(
        self,
        *,
        speech_detected: bool,
        assistant_speaking: bool,
    ) -> None:
        self.playback_overlap |= speech_detected and assistant_speaking

    def allows_audio(self, *, user_confirmed: bool) -> bool:
        return not self.playback_overlap or user_confirmed

    def reset(self) -> None:
        self.playback_overlap = False


def _is_attributed_user_segment(
    result: ActiveSpeakerResult,
    transcript: Transcript | None,
) -> bool:
    """Only accepted visible or audio-only attribution may advance a user turn."""
    return bool(result.accepted and transcript is not None and transcript.text.strip())


class AudioVisualSessionRunner:
    """Run camera presence, VAD, voice identity, and lip synchronization together."""

    def __init__(
        self,
        presence: PresenceEngine,
        voice: VoiceIdentityEngine,
        segmenter: VoiceSegmenter,
        overlap_detector: OverlapDetector,
        separator: SpeechSeparator | None = None,
        transcriber: AudioTranscriber | None = None,
        *,
        camera_index: int = 0,
        microphone_device: int | str | None = None,
        face_interval_seconds: float = 0.5,
        window_title: str = "Kinveil Audio-Visual Presence",
        on_transcript: Callable[[ActiveSpeakerResult, Transcript], None] | None = None,
        on_streaming_transcript: Callable[[StreamingTranscriptUpdate], None] | None = None,
        on_turn: Callable[[UserTurn], None] | None = None,
        on_user_speech_start: Callable[[], None] | None = None,
        assistant_speaking: Callable[[], bool] | None = None,
        assistant_visual_active: Callable[[], bool] | None = None,
        assistant_audio_level: Callable[[], float] | None = None,
        echo_canceller: EchoCanceller | None = None,
        face_enrollment_handler: Callable[[TrackSnapshot], str | None] | None = None,
        face_enrollment_observations: int = 4,
        auto_voice_enrollment: bool = False,
        voice_enrollment_observations: int = 3,
        show_transcript_overlay: bool = True,
        enable_streaming_preview: bool = True,
        streaming_preview_interval_seconds: float = 0.8,
        streaming_preview_window_seconds: float = 6.0,
    ) -> None:
        if face_enrollment_observations <= 0:
            raise ValueError("face enrollment observations must be positive")
        if voice_enrollment_observations <= 0:
            raise ValueError("voice enrollment observations must be positive")
        self.presence = presence
        self.voice = voice
        self.segmenter = segmenter
        self.overlap_detector = overlap_detector
        self.separator = separator
        self.transcriber = transcriber
        self.camera_index = camera_index
        self.microphone_device = microphone_device
        self.face_interval_seconds = face_interval_seconds
        self.window_title = window_title
        self.on_transcript = on_transcript
        self.on_streaming_transcript = on_streaming_transcript
        self.on_turn = on_turn
        self.on_user_speech_start = on_user_speech_start
        self.assistant_speaking = assistant_speaking or (lambda: False)
        self.assistant_visual_active = assistant_visual_active or self.assistant_speaking
        self.assistant_audio_level = assistant_audio_level or (lambda: 0.0)
        self.echo_canceller = echo_canceller
        self.face_enrollment_handler = face_enrollment_handler
        self.face_enrollment_observations = face_enrollment_observations
        self.auto_voice_enrollment = auto_voice_enrollment
        self.voice_enrollment_observations = voice_enrollment_observations
        self.show_transcript_overlay = show_transcript_overlay
        self.motion = MouthMotionAnalyzer()
        self.resolver = AudioVisualSpeakerResolver()
        self._events: queue.Queue[
            _VoiceEvent | StreamingTranscriptUpdate | Exception
        ] = queue.Queue()
        self._segments: queue.Queue[_QueuedSpeechSegment] = queue.Queue(maxsize=4)
        self._streaming_windows: queue.Queue[RollingSpeechWindow] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._audio_activity_lock = threading.Lock()
        self._pending_segment_starts: set[float] = set()
        self._active_speech_started_at: float | None = None
        self._confirmed_user_speech = False
        self._voice_face_agreement: dict[tuple[str, str], int] = {}
        self.turns = MultiSpeakerTurnStateMachine()
        rolling_supported = bool(
            enable_streaming_preview
            and transcriber is not None
            and getattr(transcriber, "supports_rolling_preview", False)
        )
        self._rolling_speech = (
            RollingSpeechBuffer(
                segmenter.sample_rate,
                interval_seconds=streaming_preview_interval_seconds,
                maximum_window_seconds=streaming_preview_window_seconds,
            )
            if rolling_supported
            else None
        )
        self._streaming_processor = (
            StreamingPreviewProcessor(transcriber, overlap_detector, separator)
            if rolling_supported and transcriber is not None
            else None
        )
        self._latest_streaming_utterance = 0
        self.view = KinveilSessionView(pixel_scale=2 if sys.platform == "darwin" else 1)

    def run(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required; install Kinveil's face extra") from exc
        camera = cv2.VideoCapture(self.camera_index)
        if not camera.isOpened():
            raise RuntimeError(f"cannot open camera {self.camera_index}")
        capture_thread = threading.Thread(target=self._audio_loop, daemon=True)
        processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        capture_thread.start()
        processing_thread.start()
        faces: tuple[TrackSnapshot, ...] = ()
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...] = ()
        streaming_active: dict[int, StreamingTranscriptUpdate] = {}
        active_until = 0.0
        last_face_sample = float("-inf")
        pending_enrollment: TrackSnapshot | None = None
        prompted_tracks: set[str] = set()
        status_message = ""
        status_until = float("-inf")
        first_display = True
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("camera stopped returning frames")
                now = monotonic()
                if now - last_face_sample >= self.face_interval_seconds:
                    faces = self.presence.process_frame(frame, observed_at=now)
                    last_face_sample = now
                    active_face_ids = {
                        snapshot.track_id for snapshot in self.presence.active_tracks()
                    }
                    prompted_tracks.intersection_update(active_face_ids)
                    if pending_enrollment is None:
                        pending_enrollment = self._next_enrollment_candidate(
                            faces,
                            prompted_tracks,
                        )
                        if pending_enrollment is not None:
                            prompted_tracks.add(pending_enrollment.track_id)
                self.motion.observe(frame, faces, observed_at=now)
                self._confirm_visible_user_speech(now)
                event = self._latest_event()
                if isinstance(event, Exception):
                    raise event
                if isinstance(event, StreamingTranscriptUpdate):
                    if event.utterance_id != self._latest_streaming_utterance:
                        streaming_active.clear()
                    self._latest_streaming_utterance = event.utterance_id
                    streaming_active[event.speaker_lane] = event
                    self._report_streaming_update(event)
                    active = tuple(
                        pair
                        for lane in sorted(streaming_active)
                        for pair in self._streaming_overlay(streaming_active[lane])
                    )
                    active_until = now + 1.5
                elif event is not None:
                    streaming_active.clear()
                    if event.overlap.detected:
                        if event.voices:
                            active = tuple(
                                (
                                    self._resolve_speaker(
                                        observation.voice,
                                        segment_started_at=event.started_at,
                                        segment_ended_at=event.ended_at,
                                        allow_audio_only=not event.playback_overlap,
                                    ),
                                    observation.transcript,
                                )
                                for observation in event.voices
                            )
                        else:
                            active = (
                                (
                                    ActiveSpeakerResult(
                                        None,
                                        "Unknown speaker",
                                        False,
                                        "overlap detected but speech separation is unavailable",
                                        None,
                                        "acoustic-overlap",
                                        0.0,
                                    ),
                                    None,
                                ),
                            )
                    elif event.voices:
                        observation = event.voices[0]
                        result = self._resolve_speaker(
                            observation.voice,
                            segment_started_at=event.started_at,
                            segment_ended_at=event.ended_at,
                            allow_audio_only=not event.playback_overlap,
                        )
                        active = (
                            (
                                result,
                                observation.transcript,
                            ),
                        )
                        if not event.playback_overlap and self._maybe_persist_voice(
                            result, observation.voice
                        ):
                            status_message = f"Saved voice identity for {result.label}"
                            print(status_message)
                            status_until = monotonic() + 4.0
                    self._report_transcripts(active)
                    self._report_streaming_finals(
                        active,
                        event.started_at,
                        event.ended_at,
                        event.utterance_id,
                    )
                    self._report_turns(
                        self._ingest_turn_segments(active, event.started_at, event.ended_at)
                    )
                    active_until = now + 4.0
                consumed_segment_start = (
                    event.started_at if isinstance(event, _VoiceEvent) else None
                )
                self._report_turns(
                    self._poll_turns(now, consumed_segment_started_at=consumed_segment_start)
                )
                display = self.view.render(
                    cv2,
                    frame,
                    faces,
                    active if now < active_until else (),
                    pending_enrollment=pending_enrollment,
                    status_message=status_message if now < status_until else "",
                    show_transcripts=self.show_transcript_overlay,
                    assistant_speaking=self.assistant_visual_active(),
                    assistant_audio_level=self.assistant_audio_level(),
                    now=now,
                )
                if first_display and self.view.pixel_scale > 1:
                    cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
                cv2.imshow(self.window_title, display)
                if first_display and self.view.pixel_scale > 1:
                    # Cocoa sizes the first image automatically, even in a normal window.
                    cv2.resizeWindow(self.window_title, *self.view.window_size)
                first_display = False
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if pending_enrollment is not None and key in (ord("y"), ord("Y")):
                    try:
                        result = self.face_enrollment_handler(pending_enrollment)
                        status_message = result or "Enrollment cancelled"
                    except (KeyError, ValueError) as exc:
                        status_message = str(exc)
                    pending_enrollment = None
                    status_until = monotonic() + 4.0
                elif pending_enrollment is not None and key in (ord("n"), ord("N")):
                    status_message = (
                        f"{pending_enrollment.label} remains temporary for this session"
                    )
                    pending_enrollment = None
                    status_until = monotonic() + 4.0
        finally:
            self._report_turns(self.turns.flush())
            self._stop.set()
            capture_thread.join(timeout=2.0)
            processing_thread.join(timeout=2.0)
            camera.release()
            cv2.destroyAllWindows()

    def _report_transcripts(
        self,
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
    ) -> None:
        if self.on_transcript is None:
            return
        for result, transcript in active:
            if transcript is not None and transcript.text:
                self.on_transcript(result, transcript)

    def _report_streaming_update(self, update: StreamingTranscriptUpdate) -> None:
        if self.on_streaming_transcript is not None:
            self.on_streaming_transcript(update)

    def _report_streaming_finals(
        self,
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
        started_at: float,
        ended_at: float,
        utterance_id: int = 0,
    ) -> None:
        if self.on_streaming_transcript is None:
            return
        for lane, (result, transcript) in enumerate(active):
            if transcript is None or not transcript.text.strip():
                continue
            self.on_streaming_transcript(
                StreamingTranscriptUpdate(
                    TranscriptPhase.FINAL,
                    transcript,
                    utterance_id or self._latest_streaming_utterance,
                    lane,
                    result.label,
                    started_at,
                    ended_at,
                    transcript.text,
                    result.subject_ref,
                )
            )

    @staticmethod
    def _streaming_overlay(
        update: StreamingTranscriptUpdate,
    ) -> tuple[tuple[ActiveSpeakerResult, Transcript | None], ...]:
        result = ActiveSpeakerResult(
            None,
            update.label,
            False,
            f"streaming {update.phase.value}",
            None,
            f"streaming-lane-{update.speaker_lane}",
            0.0,
            f"streaming:{update.utterance_id}:{update.speaker_lane}",
        )
        return ((result, update.transcript),)

    def _ingest_turn_segments(
        self,
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
        started_at: float,
        ended_at: float,
    ) -> tuple[UserTurn, ...]:
        ready: list[UserTurn] = []
        for result, transcript in active:
            if _is_attributed_user_segment(result, transcript):
                assert transcript is not None
                ready.extend(
                    self.turns.ingest(
                        result,
                        transcript,
                        started_at=started_at,
                        ended_at=ended_at,
                    )
                )
        return tuple(ready)

    def _report_turns(self, turns: tuple[UserTurn, ...]) -> None:
        if self.on_turn is None:
            return
        for turn in turns:
            self.on_turn(turn)

    def _poll_turns(
        self, now: float, *, consumed_segment_started_at: float | None = None
    ) -> tuple[UserTurn, ...]:
        with self._audio_activity_lock:
            if consumed_segment_started_at is not None:
                self._pending_segment_starts.discard(consumed_segment_started_at)
            self.turns.observe_speech(self._active_speech_started_at is not None)
            return self.turns.poll(
                now, pending_segment_started_at=min(self._pending_segment_starts, default=None)
            )

    def _next_enrollment_candidate(
        self,
        faces: tuple[TrackSnapshot, ...],
        prompted_tracks: set[str],
    ) -> TrackSnapshot | None:
        if self.face_enrollment_handler is None:
            return None
        return next(
            (
                face
                for face in faces
                if not face.persistent
                and face.observations >= self.face_enrollment_observations
                and face.track_id not in prompted_tracks
            ),
            None,
        )

    def _confirm_visible_user_speech(self, now: float) -> None:
        with self._audio_activity_lock:
            started_at = self._active_speech_started_at
            if started_at is None or self._confirmed_user_speech:
                return
        playback_guarded = self.assistant_speaking()
        if not self.motion.has_recent_visible_activity(
            now,
            window_seconds=min(0.65, now - started_at) if playback_guarded else 0.45,
            threshold=0.022 if playback_guarded else 0.012,
            minimum_observations=4 if playback_guarded else 2,
        ):
            return
        with self._audio_activity_lock:
            if self._active_speech_started_at != started_at:
                return
            self._confirmed_user_speech = True
        if self.on_user_speech_start is not None:
            self.on_user_speech_start()

    def _audio_loop(self) -> None:
        try:
            sounddevice = _import_sounddevice()
            block_seconds = 0.1
            block_size = int(self.segmenter.sample_rate * block_seconds)
            with sounddevice.InputStream(
                channels=1,
                dtype="float32",
                samplerate=self.segmenter.sample_rate,
                device=self.microphone_device,
            ) as stream:
                stream_started_at = monotonic()
                stream_sample_count = 0
                echo_gate = _PlaybackEchoGate()
                while not self._stop.is_set():
                    samples, _overflowed = stream.read(block_size)
                    if self.echo_canceller is not None:
                        samples = self.echo_canceller.process_capture(
                            samples, self.segmenter.sample_rate
                        )
                    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
                    stream_sample_count += waveform.size
                    segments = self.segmenter.accept(samples)
                    speech_detected = bool(
                        getattr(self.segmenter, "speech_detected", False)
                    )
                    assistant_speaking = self.assistant_speaking()
                    with self._audio_activity_lock:
                        if speech_detected and self._active_speech_started_at is None:
                            self._active_speech_started_at = monotonic() - block_seconds
                        user_confirmed = self._confirmed_user_speech
                    echo_gate.observe(
                        speech_detected=speech_detected or bool(segments),
                        assistant_speaking=assistant_speaking,
                    )
                    forward = echo_gate.allows_audio(user_confirmed=user_confirmed)
                    if self._rolling_speech is not None:
                        preview_allowed = forward and (not assistant_speaking or user_confirmed)
                        window = self._rolling_speech.accept(
                            waveform if preview_allowed else np.zeros_like(waveform),
                            speech_detected=speech_detected and preview_allowed,
                            ended_at=(
                                stream_started_at
                                + stream_sample_count / self.segmenter.sample_rate
                            ),
                        )
                        if window is not None:
                            self._queue_streaming_window(window)
                    if forward:
                        for segment in segments:
                            self._queue_segment(
                                segment,
                                stream_started_at,
                                playback_overlap=echo_gate.playback_overlap,
                            )
                    # Register completed audio before marking the microphone idle. The
                    # UI thread releases it only after it has applied the ASR result.
                    if segments or not speech_detected:
                        echo_gate.reset()
                    with self._audio_activity_lock:
                        if not speech_detected:
                            self._active_speech_started_at = None
                            self._confirmed_user_speech = False
                        elif segments:
                            self._active_speech_started_at = monotonic() - block_seconds
                            self._confirmed_user_speech = False
        except Exception as exc:
            self._events.put(exc)

    def _queue_segment(
        self, segment: SpeechSegment, stream_started_at: float, *, playback_overlap: bool = False
    ) -> None:
        waveform = np.asarray(segment.samples, dtype=np.float32).reshape(-1).copy()
        start = (
            segment.speech_start_sample
            if segment.speech_start_sample is not None else segment.start_sample
        )
        end = (
            segment.speech_end_sample
            if segment.speech_end_sample is not None else segment.end_sample
        )
        queued = _QueuedSpeechSegment(
            waveform,
            stream_started_at + start / self.segmenter.sample_rate,
            stream_started_at + end / self.segmenter.sample_rate,
            self._rolling_speech.utterance_id if self._rolling_speech is not None else 0,
            playback_overlap,
        )
        with self._audio_activity_lock:
            try:
                self._segments.put_nowait(queued)
            except queue.Full:
                try:
                    dropped = self._segments.get_nowait()
                except queue.Empty:
                    pass
                else:
                    self._pending_segment_starts.discard(dropped.started_at)
                self._segments.put_nowait(queued)
            self._pending_segment_starts.add(queued.started_at)

    def _queue_streaming_window(self, window: RollingSpeechWindow) -> None:
        try:
            self._streaming_windows.put_nowait(window)
        except queue.Full:
            self._streaming_windows.get_nowait()
            self._streaming_windows.put_nowait(window)

    def _processing_loop(self) -> None:
        try:
            while (
                not self._stop.is_set()
                or not self._segments.empty()
                or not self._streaming_windows.empty()
            ):
                try:
                    segment = self._segments.get_nowait()
                except queue.Empty:
                    if self._streaming_processor is None:
                        self._stop.wait(0.1)
                        continue
                    try:
                        window = self._streaming_windows.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    for update in self._streaming_processor.process(window):
                        self._events.put(update)
                else:
                    self._discard_obsolete_streaming_windows(segment.ended_at)
                    self._events.put(
                        self.process_audio_segment(
                            segment.samples,
                            started_at=segment.started_at,
                            ended_at=segment.ended_at,
                            utterance_id=segment.utterance_id,
                            playback_overlap=segment.playback_overlap,
                        )
                    )
        except Exception as exc:
            self._events.put(exc)

    def _discard_obsolete_streaming_windows(self, ended_at: float) -> None:
        try:
            window = self._streaming_windows.get_nowait()
        except queue.Empty:
            return
        if window.ended_at > ended_at:
            self._streaming_windows.put_nowait(window)

    def process_audio_segment(
        self,
        segment: np.ndarray,
        *,
        started_at: float | None = None,
        ended_at: float | None = None,
        utterance_id: int = 0,
        playback_overlap: bool = False,
    ) -> _VoiceEvent:
        end = monotonic() if ended_at is None else ended_at
        waveform = np.asarray(segment, dtype=np.float32).reshape(-1)
        duration = len(waveform) / self.segmenter.sample_rate
        start = end - duration if started_at is None else started_at
        overlap = self.overlap_detector.analyze(
            waveform,
            self.segmenter.sample_rate,
        )
        if overlap.detected:
            if self.separator is None:
                return _VoiceEvent((), start, end, overlap, utterance_id, playback_overlap)
            separated = self.separator.separate(waveform, self.segmenter.sample_rate)
            sources = tuple(
                source
                for source in separated.sources[:2]
                if _segment_quality(source, separated.sample_rate) > 0.0
            )
            observations = self._observe_separated_sources(
                sources,
                separated.sample_rate,
                observed_at=end,
            )
            return _VoiceEvent(observations, start, end, overlap, utterance_id, playback_overlap)
        observation = self._observe_source(
            waveform,
            self.segmenter.sample_rate,
            observed_at=end,
            allow_persistent_update=not playback_overlap,
        )
        return _VoiceEvent((observation,), start, end, overlap, utterance_id, playback_overlap)

    def _observe_separated_sources(
        self,
        sources: tuple[np.ndarray, ...],
        sample_rate: int,
        *,
        observed_at: float,
    ) -> tuple[_VoiceObservation, ...]:
        if not sources:
            return ()
        qualities = tuple(_segment_quality(source, sample_rate) for source in sources)
        batch = getattr(self.voice, "process_audio_batch", None)
        if callable(batch):
            voices = batch(
                sources,
                sample_rate,
                quality_scores=qualities,
                observed_at=observed_at,
                allow_persistent_update=False,
            )
            return tuple(
                _VoiceObservation(voice, self._transcribe_source(source, sample_rate))
                for voice, source in zip(voices, sources, strict=True)
            )
        return tuple(
            self._observe_source(
                source,
                sample_rate,
                observed_at=observed_at,
                allow_persistent_update=False,
            )
            for source in sources
        )

    def _observe_source(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        observed_at: float,
        allow_persistent_update: bool,
    ) -> _VoiceObservation:
        voice = self.voice.process_audio(
            waveform,
            sample_rate,
            quality_score=_segment_quality(waveform, sample_rate),
            observed_at=observed_at,
            allow_persistent_update=allow_persistent_update,
        )
        transcript = self._transcribe_source(waveform, sample_rate)
        return _VoiceObservation(voice, transcript)

    def _transcribe_source(
        self, waveform: np.ndarray, sample_rate: int
    ) -> Transcript | None:
        if self.transcriber is None:
            return None
        transcript = self.transcriber.transcribe_samples(waveform, sample_rate)
        text = _NON_SPEECH_MARKERS.sub(" ", transcript.text).strip()
        if not any(character.isalnum() for character in text):
            return None
        return transcript if text == transcript.text else replace(transcript, text=" ".join(text.split()))

    def _resolve_speaker(
        self,
        voice: SpeakerTrackSnapshot,
        *,
        segment_started_at: float,
        segment_ended_at: float,
        allow_audio_only: bool,
    ) -> ActiveSpeakerResult:
        result = self.resolver.resolve(
            voice,
            self.motion.history(),
            segment_started_at=segment_started_at,
            segment_ended_at=segment_ended_at,
        )
        if result.accepted or not allow_audio_only:
            return result
        audio_only_reasons = {
            "no synchronized visible mouth",
            "multiple mouths moving during speech",
            "voice identity lacks matching face identity",
        }
        if result.reason not in audio_only_reasons:
            return result
        subject_ref = (
            f"person:{voice.person_id}"
            if voice.person_id is not None
            else f"speaker:{voice.track_id}"
        )
        return ActiveSpeakerResult(
            voice.person_id,
            voice.label,
            True,
            f"audio-only speaker track; {result.reason}",
            None,
            voice.track_id,
            result.lip_score,
            subject_ref,
        )

    def _latest_event(
        self,
    ) -> _VoiceEvent | StreamingTranscriptUpdate | Exception | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def _maybe_persist_voice(
        self,
        result: ActiveSpeakerResult,
        voice: SpeakerTrackSnapshot,
    ) -> bool:
        if (
            not self.auto_voice_enrollment
            or voice.persistent
            or not result.accepted
            or result.person_id is None
        ):
            return False
        key = (voice.track_id, result.person_id)
        for existing in tuple(self._voice_face_agreement):
            if existing[0] == voice.track_id and existing != key:
                del self._voice_face_agreement[existing]
        count = self._voice_face_agreement.get(key, 0) + 1
        self._voice_face_agreement[key] = count
        if count < self.voice_enrollment_observations:
            return False
        try:
            self.voice.persist_track(
                voice.track_id,
                result.person_id,
                voice_consent=True,
                minimum_quality=0.35,
                minimum_samples=2,
            )
        except ValueError:
            return False
        del self._voice_face_agreement[key]
        return True
