from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

SEPFORMER_WHAM_REVISION = "3f70635a1a640713e5af867b35de7929834bdeda"


@dataclass(frozen=True)
class SeparatedSources:
    sources: tuple[np.ndarray, ...]
    sample_rate: int


class SpeechSeparator(Protocol):
    def separate(self, samples: np.ndarray, sample_rate: int) -> SeparatedSources: ...


class ContinuousSpeechSeparator:
    """Apply a local separator to overlapping windows and keep output lanes stable."""

    def __init__(
        self,
        separator: SpeechSeparator,
        *,
        window_seconds: float = 3.0,
        overlap_seconds: float = 1.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("separation window must be positive")
        if not 0 < overlap_seconds < window_seconds:
            raise ValueError("separation overlap must be positive and smaller than window")
        self.separator = separator
        self.window_seconds = window_seconds
        self.overlap_seconds = overlap_seconds

    def separate(self, samples: np.ndarray, sample_rate: int) -> SeparatedSources:
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if waveform.size == 0 or not np.all(np.isfinite(waveform)):
            raise ValueError("audio samples must be finite and non-empty")
        window = max(1, int(round(self.window_seconds * sample_rate)))
        overlap = max(1, int(round(self.overlap_seconds * sample_rate)))
        if waveform.size <= window:
            return self.separator.separate(waveform, sample_rate)

        hop = window - overlap
        starts = list(range(0, waveform.size, hop))
        if starts[-1] + overlap >= waveform.size:
            starts.pop()
        lanes: list[np.ndarray] | None = None
        output_rate: int | None = None
        output_overlap = 0
        for start in starts:
            chunk = waveform[start : min(waveform.size, start + window)]
            separated = self.separator.separate(chunk, sample_rate)
            current = [np.asarray(source, dtype=np.float32).reshape(-1) for source in separated.sources]
            if not current:
                continue
            if output_rate is None:
                output_rate = separated.sample_rate
                output_overlap = max(
                    1,
                    int(round(self.overlap_seconds * output_rate)),
                )
                lanes = [source.copy() for source in current]
                continue
            if separated.sample_rate != output_rate or lanes is None:
                raise ValueError("separator output format changed between windows")
            if len(current) != len(lanes):
                raise ValueError("separator source count changed between windows")
            current = self._align_sources(lanes, current, output_overlap)
            lanes = [
                self._crossfade(existing, incoming, output_overlap)
                for existing, incoming in zip(lanes, current, strict=True)
            ]
        if lanes is None or output_rate is None:
            return self.separator.separate(waveform, sample_rate)
        expected = int(round(waveform.size * output_rate / sample_rate))
        return SeparatedSources(
            tuple(np.ascontiguousarray(lane[:expected], dtype=np.float32) for lane in lanes),
            output_rate,
        )

    @staticmethod
    def _align_sources(
        existing: list[np.ndarray],
        incoming: list[np.ndarray],
        overlap: int,
    ) -> list[np.ndarray]:
        if len(existing) != 2:
            return incoming
        direct = sum(
            _overlap_similarity(left, right, overlap)
            for left, right in zip(existing, incoming, strict=True)
        )
        swapped = _overlap_similarity(existing[0], incoming[1], overlap) + _overlap_similarity(
            existing[1], incoming[0], overlap
        )
        return [incoming[1], incoming[0]] if swapped > direct else incoming

    @staticmethod
    def _crossfade(existing: np.ndarray, incoming: np.ndarray, overlap: int) -> np.ndarray:
        count = min(overlap, existing.size, incoming.size)
        if count <= 0:
            return np.concatenate((existing, incoming))
        fade_in = np.linspace(0.0, 1.0, count, endpoint=False, dtype=np.float32)
        blended = existing[-count:] * (1.0 - fade_in) + incoming[:count] * fade_in
        return np.concatenate((existing[:-count], blended, incoming[count:]))


class SpeechBrainSepFormerSeparator:
    """Two-speaker separation backed by a local SpeechBrain SepFormer model."""

    def __init__(self, model_directory: Path) -> None:
        hyperparams = model_directory / "hyperparams.yaml"
        if not hyperparams.is_file():
            raise FileNotFoundError(f"SepFormer model not found: {hyperparams}")
        try:
            from speechbrain.inference.separation import SepformerSeparation
        except ImportError as exc:
            raise RuntimeError(
                "speech separation requires Kinveil's separation extra: "
                "python -m pip install -e '.[separation]'"
            ) from exc
        self._model = SepformerSeparation.from_hparams(
            source=str(model_directory),
            savedir=str(model_directory),
            run_opts={"device": "cpu"},
        )
        self.sample_rate = int(self._model.hparams.sample_rate)

    def separate(self, samples: np.ndarray, sample_rate: int) -> SeparatedSources:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size == 0 or not np.all(np.isfinite(waveform)):
            raise ValueError("audio samples must be finite and non-empty")
        try:
            import torch
            import torchaudio.functional as audio_functional
        except ImportError as exc:
            raise RuntimeError("speech separation requires Kinveil's separation extra") from exc

        batch = torch.from_numpy(waveform).unsqueeze(0)
        if sample_rate != self.sample_rate:
            batch = audio_functional.resample(batch, sample_rate, self.sample_rate)
        with torch.inference_mode():
            separated = self._model.separate_batch(batch).detach().cpu()[0]
        sources = tuple(
            np.ascontiguousarray(separated[:, index].numpy(), dtype=np.float32)
            for index in range(separated.shape[-1])
        )
        return SeparatedSources(sources, self.sample_rate)


def install_sepformer_model(
    directory: Path,
    *,
    accept_model_license: bool,
    source: str = "speechbrain/sepformer-wham",
    revision: str = SEPFORMER_WHAM_REVISION,
) -> Path:
    """Download only the inference files SpeechBrain declares for SepFormer."""
    if not accept_model_license:
        raise ValueError("the Apache-2.0 SepFormer model license must be accepted")
    try:
        from speechbrain.inference.separation import SepformerSeparation
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy
    except ImportError as exc:
        raise RuntimeError(
            "install Kinveil's separation extra first: python -m pip install -e '.[separation]'"
        ) from exc
    directory.mkdir(parents=True, exist_ok=True)
    SepformerSeparation.from_hparams(
        source=source,
        savedir=str(directory),
        run_opts={"device": "cpu"},
        local_strategy=LocalStrategy.COPY,
        fetch_config=FetchConfig(revision=revision),
    )
    return directory


def _overlap_similarity(left: np.ndarray, right: np.ndarray, overlap: int) -> float:
    count = min(overlap, left.size, right.size)
    if count <= 0:
        return 0.0
    tail = np.asarray(left[-count:], dtype=np.float64)
    head = np.asarray(right[:count], dtype=np.float64)
    denominator = float(np.linalg.norm(tail) * np.linalg.norm(head))
    return abs(float(tail @ head) / denominator) if denominator > 1e-12 else 0.0
