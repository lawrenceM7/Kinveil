import numpy as np

from kinveil.audio.voice import ContinuousSpeechSeparator, SeparatedSources


class SwappingWindowSeparator:
    def __init__(self, source_a: np.ndarray, source_b: np.ndarray) -> None:
        self.source_a = source_a
        self.source_b = source_b
        self.calls = 0

    def separate(self, _samples: np.ndarray, sample_rate: int) -> SeparatedSources:
        start = self.calls * 20
        end = min(start + 30, self.source_a.size)
        sources = (self.source_a[start:end], self.source_b[start:end])
        if self.calls % 2:
            sources = tuple(reversed(sources))
        self.calls += 1
        return SeparatedSources(sources, sample_rate)


def test_continuous_separator_corrects_source_permutation_between_windows() -> None:
    random = np.random.default_rng(7)
    source_a = random.normal(size=50).astype(np.float32)
    source_b = random.normal(size=50).astype(np.float32)
    separator = ContinuousSpeechSeparator(
        SwappingWindowSeparator(source_a, source_b),
        window_seconds=3.0,
        overlap_seconds=1.0,
    )

    separated = separator.separate(source_a + source_b, sample_rate=10)

    assert len(separated.sources) == 2
    assert np.allclose(separated.sources[0], source_a)
    assert np.allclose(separated.sources[1], source_b)
