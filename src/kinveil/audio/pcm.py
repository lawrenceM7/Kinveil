import numpy as np


def resample_mono(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if not waveform.size or source_rate == target_rate:
        return waveform.copy()
    target_size = max(1, round(waveform.size * target_rate / source_rate))
    source_positions = np.arange(waveform.size, dtype=np.float64)
    target_positions = np.arange(target_size, dtype=np.float64) * source_rate / target_rate
    return np.interp(target_positions, source_positions, waveform).astype(np.float32)
