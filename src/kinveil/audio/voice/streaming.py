from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from kinveil.audio.stt import AudioTranscriber, Transcript

from .live import _segment_quality
from .overlap import OverlapDetector
from .separation import SpeechSeparator


class TranscriptPhase(str, Enum):
    PARTIAL = "partial"
    STABLE = "stable"
    FINAL = "final"


@dataclass(frozen=True)
class RollingSpeechWindow:
    utterance_id: int
    samples: np.ndarray
    sample_rate: int
    started_at: float
    ended_at: float


@dataclass(frozen=True)
class StreamingTranscriptUpdate:
    phase: TranscriptPhase
    transcript: Transcript
    utterance_id: int
    speaker_lane: int
    label: str
    started_at: float
    ended_at: float
    stable_text: str = ""
    subject_ref: str | None = None


class RollingSpeechBuffer:
    """Build bounded ASR snapshots while VAD reports active speech."""

    def __init__(
        self,
        sample_rate: int,
        *,
        pre_roll_seconds: float = 0.3,
        minimum_audio_seconds: float = 0.8,
        interval_seconds: float = 0.8,
        maximum_window_seconds: float = 6.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0 <= pre_roll_seconds < maximum_window_seconds:
            raise ValueError("pre-roll must be non-negative and smaller than the window")
        if minimum_audio_seconds <= 0 or interval_seconds <= 0:
            raise ValueError("streaming ASR timing must be positive")
        if maximum_window_seconds < minimum_audio_seconds:
            raise ValueError("maximum window must contain the minimum audio")
        self.sample_rate = sample_rate
        self.pre_roll_samples = round(pre_roll_seconds * sample_rate)
        self.minimum_audio_samples = round(minimum_audio_seconds * sample_rate)
        self.interval_samples = round(interval_seconds * sample_rate)
        self.maximum_window_samples = round(maximum_window_seconds * sample_rate)
        self._history = np.empty(0, dtype=np.float32)
        self._active = np.empty(0, dtype=np.float32)
        self._was_speaking = False
        self._samples_until_preview = self.minimum_audio_samples
        self._utterance_id = 0

    @property
    def utterance_id(self) -> int:
        return self._utterance_id

    def accept(
        self,
        samples: np.ndarray,
        *,
        speech_detected: bool,
        ended_at: float,
    ) -> RollingSpeechWindow | None:
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            return None
        history_before = self._history
        self._history = np.concatenate((self._history, waveform))
        if self.pre_roll_samples == 0:
            self._history = np.empty(0, dtype=np.float32)
        elif self._history.size > self.pre_roll_samples:
            self._history = self._history[-self.pre_roll_samples :]

        if not speech_detected:
            self._active = np.empty(0, dtype=np.float32)
            self._was_speaking = False
            self._samples_until_preview = self.minimum_audio_samples
            return None

        if not self._was_speaking:
            self._utterance_id += 1
            self._active = np.concatenate((history_before, waveform))
            self._samples_until_preview = self.minimum_audio_samples
        else:
            self._active = np.concatenate((self._active, waveform))
        self._was_speaking = True

        if self._active.size < self._samples_until_preview:
            return None
        self._samples_until_preview = self._active.size + self.interval_samples
        window = self._active[-self.maximum_window_samples :].copy()
        duration = window.size / self.sample_rate
        return RollingSpeechWindow(
            self._utterance_id,
            window,
            self.sample_rate,
            ended_at - duration,
            ended_at,
        )


class TranscriptStabilizer:
    """Promote unchanged hypothesis prefixes without treating them as final."""

    def __init__(self, *, minimum_stable_characters: int = 2) -> None:
        if minimum_stable_characters <= 0:
            raise ValueError("minimum stable text length must be positive")
        self.minimum_stable_characters = minimum_stable_characters
        self.previous_text = ""
        self.stable_text = ""

    def observe(self, text: str) -> tuple[TranscriptPhase, str] | None:
        current = text.strip()
        if not current:
            return None
        common = _common_prefix(self.previous_text, current)
        if self.stable_text and not current.startswith(self.stable_text):
            self.stable_text = ""
        promoted = (
            common
            if len(common) >= self.minimum_stable_characters
            and len(common) > len(self.stable_text)
            else ""
        )
        changed = current != self.previous_text
        self.previous_text = current
        if promoted:
            self.stable_text = promoted
            return TranscriptPhase.STABLE, self.stable_text
        if changed:
            return TranscriptPhase.PARTIAL, self.stable_text
        return None


class StreamingPreviewProcessor:
    """Run best-effort rolling ASR without mutating voice identity state."""

    def __init__(
        self,
        transcriber: AudioTranscriber,
        overlap_detector: OverlapDetector,
        separator: SpeechSeparator | None,
        *,
        maximum_separation_preview_seconds: float = 3.0,
    ) -> None:
        if maximum_separation_preview_seconds <= 0:
            raise ValueError("separation preview duration must be positive")
        self.transcriber = transcriber
        self.overlap_detector = overlap_detector
        self.separator = separator
        self.maximum_separation_preview_seconds = maximum_separation_preview_seconds
        self._utterance_id: int | None = None
        self._stabilizers: dict[int, TranscriptStabilizer] = {}
        self._previous_sources: tuple[
            tuple[np.ndarray, ...], int, float, float
        ] | None = None

    def process(
        self,
        window: RollingSpeechWindow,
    ) -> tuple[StreamingTranscriptUpdate, ...]:
        if window.utterance_id != self._utterance_id:
            self._utterance_id = window.utterance_id
            self._stabilizers.clear()
            self._previous_sources = None
        overlap = self.overlap_detector.analyze(window.samples, window.sample_rate)
        sources: tuple[np.ndarray, ...] = (window.samples,)
        source_rate = window.sample_rate
        source_started_at = window.started_at
        if overlap.detected and self.separator is not None:
            separation_limit = round(
                self.maximum_separation_preview_seconds * window.sample_rate
            )
            separation_input = window.samples[-separation_limit:]
            separation_start = window.ended_at - (
                separation_input.size / window.sample_rate
            )
            source_started_at = separation_start
            separated = self.separator.separate(separation_input, window.sample_rate)
            sources = tuple(
                source
                for source in separated.sources[:2]
                if _segment_quality(source, separated.sample_rate) > 0.0
            )
            source_rate = separated.sample_rate
            sources = self._align_source_lanes(
                sources,
                source_rate,
                separation_start,
                window.ended_at,
            )

        updates: list[StreamingTranscriptUpdate] = []
        for lane, source in enumerate(sources):
            transcript = self.transcriber.transcribe_samples(source, source_rate)
            stabilizer = self._stabilizers.setdefault(lane, TranscriptStabilizer())
            state = stabilizer.observe(transcript.text)
            if state is None:
                continue
            phase, stable_text = state
            updates.append(
                StreamingTranscriptUpdate(
                    phase,
                    transcript,
                    window.utterance_id,
                    lane,
                    f"Speaker {lane + 1}",
                    source_started_at,
                    window.ended_at,
                    stable_text,
                )
            )
        return tuple(updates)

    def _align_source_lanes(
        self,
        sources: tuple[np.ndarray, ...],
        sample_rate: int,
        started_at: float,
        ended_at: float,
    ) -> tuple[np.ndarray, ...]:
        previous = self._previous_sources
        aligned = sources
        if previous is not None and len(sources) == 2 and len(previous[0]) == 2:
            previous_sources, previous_rate, previous_start, previous_end = previous
            direct = sum(
                _timed_source_similarity(
                    old,
                    previous_rate,
                    previous_start,
                    previous_end,
                    new,
                    sample_rate,
                    started_at,
                    ended_at,
                )
                for old, new in zip(previous_sources, sources, strict=True)
            )
            swapped = sum(
                _timed_source_similarity(
                    old,
                    previous_rate,
                    previous_start,
                    previous_end,
                    new,
                    sample_rate,
                    started_at,
                    ended_at,
                )
                for old, new in zip(previous_sources, reversed(sources), strict=True)
            )
            if swapped > direct:
                aligned = (sources[1], sources[0])
        self._previous_sources = (
            tuple(source.copy() for source in aligned),
            sample_rate,
            started_at,
            ended_at,
        )
        return aligned


def _common_prefix(left: str, right: str) -> str:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return right[:index].rstrip()


def _timed_source_similarity(
    left: np.ndarray,
    left_rate: int,
    left_start: float,
    left_end: float,
    right: np.ndarray,
    right_rate: int,
    right_start: float,
    right_end: float,
) -> float:
    overlap_start = max(left_start, right_start)
    overlap_end = min(left_end, right_end)
    if overlap_end <= overlap_start:
        return 0.0
    left_first = max(0, round((overlap_start - left_start) * left_rate))
    right_first = max(0, round((overlap_start - right_start) * right_rate))
    duration = overlap_end - overlap_start
    left_count = min(round(duration * left_rate), left.size - left_first)
    right_count = min(round(duration * right_rate), right.size - right_first)
    if left_count <= 0 or right_count <= 0:
        return 0.0
    count = min(left_count, right_count)
    left_view = np.asarray(left[left_first : left_first + count], dtype=np.float64)
    right_view = np.asarray(right[right_first : right_first + count], dtype=np.float64)
    denominator = float(np.linalg.norm(left_view) * np.linalg.norm(right_view))
    return (
        abs(float(left_view @ right_view) / denominator)
        if denominator > 1e-12
        else 0.0
    )
