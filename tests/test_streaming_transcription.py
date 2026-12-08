import numpy as np

from kinveil.audio import Transcript
from kinveil.audio.voice import (
    RollingSpeechBuffer,
    RollingSpeechWindow,
    SeparatedSources,
    StreamingPreviewProcessor,
    TranscriptPhase,
    TranscriptStabilizer,
)
from kinveil.audio.voice.overlap import OverlapDetection


class NeverOverlap:
    def analyze(self, samples, sample_rate):
        del samples, sample_rate
        return OverlapDetection(False, 0.0, 0.0, 1)


class AlwaysOverlap:
    def analyze(self, samples, sample_rate):
        del samples, sample_rate
        return OverlapDetection(True, 0.5, 0.5, 2)


class TwoSources:
    def separate(self, samples, sample_rate):
        del samples
        return SeparatedSources(
            (
                np.full(sample_rate, 0.2, dtype=np.float32),
                np.full(sample_rate, -0.2, dtype=np.float32),
            ),
            sample_rate,
        )


class SwappingSources:
    def __init__(self):
        self.calls = 0

    def separate(self, samples, sample_rate):
        del samples
        source_a = np.resize(np.array([0.4, 0.0], dtype=np.float32), sample_rate)
        source_b = np.resize(np.array([0.0, 0.4], dtype=np.float32), sample_rate)
        sources = (source_a, source_b)
        if self.calls:
            sources = tuple(reversed(sources))
        self.calls += 1
        return SeparatedSources(sources, sample_rate)


class RecordingSeparator(TwoSources):
    def __init__(self):
        self.sample_counts = []

    def separate(self, samples, sample_rate):
        self.sample_counts.append(len(samples))
        return super().separate(samples, sample_rate)


class SequenceTranscriber:
    supports_rolling_preview = True

    def __init__(self, texts):
        self.texts = iter(texts)

    def transcribe_samples(self, samples, sample_rate):
        return Transcript(
            next(self.texts),
            "zh-en",
            audio_duration=len(samples) / sample_rate,
        )


class MarkerTranscriber:
    def transcribe_samples(self, samples, sample_rate):
        del sample_rate
        return Transcript("甲在说话" if samples[0] > 0 else "乙在说话")


def test_rolling_buffer_includes_pre_roll_and_drops_stale_silence():
    buffer = RollingSpeechBuffer(
        10,
        pre_roll_seconds=0.3,
        minimum_audio_seconds=0.5,
        interval_seconds=0.4,
        maximum_window_seconds=1.0,
    )

    assert buffer.accept(
        np.array([0, 1, 2], dtype=np.float32),
        speech_detected=False,
        ended_at=0.3,
    ) is None
    first = buffer.accept(
        np.array([3, 4], dtype=np.float32),
        speech_detected=True,
        ended_at=0.5,
    )
    assert first is not None
    assert first.samples.tolist() == [0, 1, 2, 3, 4]
    assert first.started_at == 0.0

    assert buffer.accept(
        np.array([5, 6], dtype=np.float32),
        speech_detected=True,
        ended_at=0.7,
    ) is None
    second = buffer.accept(
        np.array([7, 8], dtype=np.float32),
        speech_detected=True,
        ended_at=0.9,
    )
    assert second is not None
    assert second.utterance_id == first.utterance_id

    buffer.accept(np.zeros(2, dtype=np.float32), speech_detected=False, ended_at=1.1)
    next_utterance = buffer.accept(
        np.ones(3, dtype=np.float32),
        speech_detected=True,
        ended_at=1.4,
    )
    assert next_utterance is not None
    assert next_utterance.utterance_id == first.utterance_id + 1


def test_stabilizer_promotes_repeated_hypothesis_without_finalizing_it():
    stabilizer = TranscriptStabilizer()

    assert stabilizer.observe("我想讨论") == (TranscriptPhase.PARTIAL, "")
    assert stabilizer.observe("我想讨论") == (
        TranscriptPhase.STABLE,
        "我想讨论",
    )
    assert stabilizer.observe("我想讨论一下") == (
        TranscriptPhase.PARTIAL,
        "我想讨论",
    )


def test_preview_processor_emits_partial_then_stable_for_same_utterance():
    processor = StreamingPreviewProcessor(
        SequenceTranscriber(("我想讨论", "我想讨论")),
        NeverOverlap(),
        None,
    )
    samples = np.ones(16_000, dtype=np.float32)

    first = processor.process(RollingSpeechWindow(1, samples, 16_000, 0.0, 1.0))
    second = processor.process(RollingSpeechWindow(1, samples, 16_000, 0.0, 1.8))

    assert first[0].phase is TranscriptPhase.PARTIAL
    assert second[0].phase is TranscriptPhase.STABLE
    assert second[0].stable_text == "我想讨论"


def test_preview_processor_separates_two_overlapping_speakers():
    processor = StreamingPreviewProcessor(
        SequenceTranscriber(("甲在说话", "乙在说话")),
        AlwaysOverlap(),
        TwoSources(),
    )
    window = RollingSpeechWindow(
        1,
        np.ones(16_000, dtype=np.float32),
        16_000,
        0.0,
        1.0,
    )

    updates = processor.process(window)

    assert [(item.speaker_lane, item.transcript.text) for item in updates] == [
        (0, "甲在说话"),
        (1, "乙在说话"),
    ]
    assert all(item.phase is TranscriptPhase.PARTIAL for item in updates)


def test_preview_processor_keeps_source_lanes_stable_between_windows():
    processor = StreamingPreviewProcessor(
        MarkerTranscriber(),
        AlwaysOverlap(),
        SwappingSources(),
    )
    samples = np.ones(16_000, dtype=np.float32)

    first = processor.process(RollingSpeechWindow(1, samples, 16_000, 0.0, 1.0))
    second = processor.process(RollingSpeechWindow(1, samples, 16_000, 0.0, 1.8))

    assert [item.transcript.text for item in first] == ["甲在说话", "乙在说话"]
    assert [item.transcript.text for item in second] == ["甲在说话", "乙在说话"]
    assert all(item.phase is TranscriptPhase.STABLE for item in second)


def test_overlap_preview_caps_expensive_separation_to_three_seconds():
    separator = RecordingSeparator()
    processor = StreamingPreviewProcessor(
        SequenceTranscriber(("甲", "乙")),
        AlwaysOverlap(),
        separator,
    )
    window = RollingSpeechWindow(
        1,
        np.ones(96_000, dtype=np.float32),
        16_000,
        0.0,
        6.0,
    )

    processor.process(window)

    assert separator.sample_counts == [48_000]
