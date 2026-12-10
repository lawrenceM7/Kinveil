from __future__ import annotations

import hashlib
import io
import os
import queue
import re
import shutil
import tarfile
import tempfile
import threading
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path
from time import monotonic
from typing import Protocol
from urllib.request import Request, urlopen

import numpy as np

from .pcm import resample_mono

KOKORO_ARCHIVE_NAME = "kokoro-multi-lang-v1_0.tar.bz2"
KOKORO_DOWNLOAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"tts-models/{KOKORO_ARCHIVE_NAME}"
)
KOKORO_ARCHIVE_SHA256 = "60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4"
KOKORO_LICENSE = "Apache-2.0"
KOKORO_SOURCE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models"
DEFAULT_KOKORO_VOICE_ID = 3  # af_heart, American English
KOKORO_ENGLISH_VOICE_IDS = range(28)
_ENGLISH_LEXICON_FILES = ("lexicon-us-en.txt", "lexicon-gb-en.txt")
_SENTENCE_END = re.compile(r"""(?:[。！？!?；;]+|\.(?=["'”’)\]]*\s))["'”’)\]]*|\n+""")
_ENGLISH_ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|[A-Z](?:\.[A-Z])*)\.$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SynthesizedSpeech:
    audio: bytes
    media_type: str
    sample_rate: int


class TextToSpeech(Protocol):
    def synthesize(self, text: str, voice: str | None = None) -> SynthesizedSpeech: ...


class AudioPlayer(Protocol):
    def play(self, speech: SynthesizedSpeech, stop: threading.Event) -> bool: ...


class AudioPlaybackError(RuntimeError):
    """The selected output stopped accepting audio."""


class SpeechOutputState(str, Enum):
    IDLE = "idle"
    SYNTHESIZING = "synthesizing"
    PLAYING = "playing"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


@dataclass(frozen=True)
class _SpeechJob:
    generation: int
    text: str
    voice: str | None


@dataclass(frozen=True)
class _PreparedSpeech:
    job: _SpeechJob
    speech: SynthesizedSpeech


class SpeechOutputStream:
    """Turn incremental model text into sentence-sized speech jobs."""

    def __init__(self, output: SpeechOutputManager, generation: int, voice: str | None):
        self._output = output
        self._generation = generation
        self._voice = voice
        self._buffer = ""
        self._closed = False

    def feed(self, text: str) -> None:
        if self._closed or not text:
            return
        self._buffer += text
        ready, self._buffer = _take_complete_speech_sentences(self._buffer)
        for sentence in ready:
            self._output._append(self._generation, sentence, self._voice)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._buffer.strip():
            self._output._append(self._generation, self._buffer, self._voice)
        self._buffer = ""
        self._output._finish_stream(self._generation)


class SoundDeviceAudioPlayer:
    """Play synthesized mono WAV audio in interruptible short blocks."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        block_seconds: float = 0.05,
        on_render_audio: Callable[[np.ndarray, int], None] | None = None,
    ) -> None:
        if block_seconds <= 0:
            raise ValueError("block_seconds must be positive")
        self.device = device
        self.block_seconds = block_seconds
        self.on_render_audio = on_render_audio

    def play(self, speech: SynthesizedSpeech, stop: threading.Event) -> bool:
        if stop.is_set():
            return False
        if speech.media_type != "audio/wav":
            raise ValueError(f"unsupported synthesized media type: {speech.media_type}")
        samples, sample_rate = _decode_pcm_wav(speech.audio)
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError(
                "speaker playback requires Kinveil's voice extra"
            ) from exc
        output_name = "the default audio output" if self.device is None else str(self.device)
        for attempt in range(2):
            try:
                device = sounddevice.query_devices(self.device, kind="output")
                output_name = device["name"].strip()
                output_rate = round(device["default_samplerate"])
                channels = min(2, device["max_output_channels"])
                stream = sounddevice.OutputStream(
                    channels=channels,
                    dtype="float32",
                    samplerate=output_rate,
                    device=device["index"],
                )
                try:
                    stream.start()
                except sounddevice.PortAudioError:
                    stream.close()
                    raise
                break
            except (sounddevice.PortAudioError, ValueError) as exc:
                if attempt:
                    raise AudioPlaybackError(
                        f"Could not open {output_name}. Check your audio output or select a "
                        f"device with --output-device. ({exc})"
                    ) from exc
                if stop.wait(0.15):
                    return False

        try:
            if output_rate != sample_rate:
                samples = resample_mono(samples, sample_rate, output_rate)
            block_size = max(1, int(output_rate * self.block_seconds))
            for offset in range(0, samples.size, block_size):
                if stop.is_set():
                    stream.abort(ignore_errors=True)
                    return False
                block = samples[offset : offset + block_size]
                if self.on_render_audio is not None:
                    self.on_render_audio(block, output_rate)
                stream.write(np.repeat(block[:, None], channels, axis=1))
            stream.stop(ignore_errors=False)
        except sounddevice.PortAudioError as exc:
            raise AudioPlaybackError(f"Playback on {output_name} was interrupted. ({exc})") from exc
        finally:
            stream.close()
        return not stop.is_set()


class SpeechOutputManager:
    """Prepare upcoming sentences while playing the current sentence."""

    def __init__(
        self,
        tts: TextToSpeech,
        player: AudioPlayer,
        *,
        on_error: Callable[[Exception], None] | None = None,
        echo_grace_seconds: float = 1.5,
        echo_text_window_seconds: float = 8.0,
    ) -> None:
        if echo_grace_seconds < 0 or echo_text_window_seconds < 0:
            raise ValueError("echo suppression durations cannot be negative")
        self.tts = tts
        self.player = player
        self.on_error = on_error
        self.echo_grace_seconds = echo_grace_seconds
        self.echo_text_window_seconds = echo_text_window_seconds
        self._jobs: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._prepared: queue.Queue[_PreparedSpeech | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._stop_playback = threading.Event()
        self._generation = 0
        self._closed = False
        self._interrupted = False
        self._playing_generation: int | None = None
        self._last_playback_at = float("-inf")
        self._recent_spoken: deque[tuple[float, str]] = deque(maxlen=12)
        self._open_stream_generation: int | None = None
        self._pending_jobs = 0
        self._synthesis_worker = threading.Thread(
            target=self._synthesize,
            name="kinveil-speech-synthesis",
            daemon=True,
        )
        self._playback_worker = threading.Thread(
            target=self._play,
            name="kinveil-speech-playback",
            daemon=True,
        )
        self._synthesis_worker.start()
        self._playback_worker.start()

    @property
    def state(self) -> SpeechOutputState:
        with self._lock:
            if self._closed:
                return SpeechOutputState.CLOSED
            if self._playing_generation == self._generation:
                return SpeechOutputState.PLAYING
            if self._pending_jobs:
                return SpeechOutputState.SYNTHESIZING
            return SpeechOutputState.INTERRUPTED if self._interrupted else SpeechOutputState.IDLE

    @property
    def active(self) -> bool:
        return self.state in {
            SpeechOutputState.SYNTHESIZING,
            SpeechOutputState.PLAYING,
        }

    @property
    def echo_suppression_active(self) -> bool:
        with self._lock:
            return (
                self._open_stream_generation == self._generation
                or self._pending_jobs > 0
                or (
                    monotonic() - self._last_playback_at
                    <= self.echo_grace_seconds
                )
            )

    def is_likely_echo(self, text: str) -> bool:
        candidate = _echo_comparison_text(text)
        if len(candidate) < 4:
            return False
        now = monotonic()
        with self._lock:
            self._expire_recent_spoken(now)
            recent = tuple(value for _, value in self._recent_spoken)
        for spoken in recent:
            shorter = min(len(candidate), len(spoken))
            if shorter >= 6 and (candidate in spoken or spoken in candidate):
                return True
            if SequenceMatcher(None, candidate, spoken).ratio() >= 0.72:
                return True
        return False

    def speak(self, text: str, *, voice: str | None = None) -> int | None:
        content = text.strip()
        if not content:
            return None
        stream = self.open_stream(voice=voice)
        generation = stream._generation
        stream.feed(content)
        stream.close()
        return generation

    def open_stream(self, *, voice: str | None = None) -> SpeechOutputStream:
        with self._lock:
            if self._closed:
                raise RuntimeError("speech output is closed")
            self._generation += 1
            generation = self._generation
            self._pending_jobs = 0
            self._open_stream_generation = generation
            self._stop_playback.set()
            self._stop_playback = threading.Event()
            self._interrupted = False
        return SpeechOutputStream(self, generation, voice)

    def _append(self, generation: int, text: str, voice: str | None) -> None:
        sentences = split_for_speech(text)
        with self._lock:
            if self._closed or generation != self._generation:
                return
            self._pending_jobs += len(sentences)
            for sentence in sentences:
                self._jobs.put(_SpeechJob(generation, sentence, voice))

    def _finish_stream(self, generation: int) -> None:
        with self._idle:
            if self._open_stream_generation == generation:
                self._open_stream_generation = None
                self._idle.notify_all()

    def wait_until_idle(self) -> None:
        """Wait until the current stream and all its queued playback have finished."""
        with self._idle:
            self._idle.wait_for(
                lambda: self._closed
                or (self._open_stream_generation is None and self._pending_jobs == 0)
            )

    def interrupt(self) -> bool:
        with self._idle:
            return self._interrupt_locked()

    def _interrupt_locked(self) -> bool:
        was_active = self._pending_jobs > 0
        self._generation += 1
        self._open_stream_generation = None
        self._pending_jobs = 0
        self._stop_playback.set()
        self._interrupted |= was_active
        self._idle.notify_all()
        return was_active

    def close(self, *, wait: bool = True) -> None:
        with self._idle:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            self._stop_playback.set()
            self._jobs.put(None)
            self._idle.notify_all()
        if wait:
            self._synthesis_worker.join()
            self._playback_worker.join()

    def _synthesize(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                self._prepared.put(None)
                return
            if not self._is_current(job.generation):
                continue
            try:
                speech = self.tts.synthesize(job.text, voice=job.voice)
            except Exception as exc:
                self._report_error(job.generation, exc)
                self._complete_job(job.generation)
                continue
            prepared = _PreparedSpeech(job, speech)
            while self._is_current(job.generation):
                try:
                    self._prepared.put(prepared, timeout=0.05)
                except queue.Full:
                    continue
                break

    def _play(self) -> None:
        while True:
            prepared = self._prepared.get()
            if prepared is None:
                return
            job = prepared.job
            stop = self._begin_playback(job)
            if stop is None:
                continue
            try:
                self.player.play(prepared.speech, stop)
            except AudioPlaybackError as exc:
                self._report_error(job.generation, exc)
                with self._idle:
                    if self._generation == job.generation:
                        self._interrupt_locked()
            except Exception as exc:
                self._report_error(job.generation, exc)
            finally:
                self._end_playback()
                self._complete_job(job.generation)

    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return not self._closed and generation == self._generation

    def _report_error(self, generation: int, exc: Exception) -> None:
        if self.on_error is not None and self._is_current(generation):
            self.on_error(exc)

    def _begin_playback(self, job: _SpeechJob) -> threading.Event | None:
        with self._lock:
            if self._closed or job.generation != self._generation:
                return None
            self._playing_generation = job.generation
            now = monotonic()
            self._last_playback_at = now
            self._expire_recent_spoken(now)
            comparison = _echo_comparison_text(job.text)
            if comparison:
                self._recent_spoken.append((now, comparison))
            return self._stop_playback

    def _end_playback(self) -> None:
        with self._lock:
            self._playing_generation = None
            self._last_playback_at = monotonic()

    def _complete_job(self, generation: int) -> None:
        with self._idle:
            if generation == self._generation and self._pending_jobs > 0:
                self._pending_jobs -= 1
                if self._pending_jobs == 0:
                    self._idle.notify_all()

    def _expire_recent_spoken(self, now: float) -> None:
        cutoff = now - self.echo_text_window_seconds
        while self._recent_spoken and self._recent_spoken[0][0] < cutoff:
            self._recent_spoken.popleft()

    def __enter__(self) -> SpeechOutputManager:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _echo_comparison_text(text: str) -> str:
    normalized = normalize_for_speech(text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _take_complete_speech_sentences(text: str) -> tuple[tuple[str, ...], str]:
    boundaries = _sentence_boundaries(text)
    if not boundaries:
        return (), text
    boundary = boundaries[-1]
    return split_for_speech(text[:boundary]), text[boundary:]


def _sentence_boundaries(text: str) -> tuple[int, ...]:
    # A streamed ASCII period needs following whitespace to distinguish a
    # sentence from a decimal or a word whose next token has not arrived.
    return tuple(
        match.end()
        for match in _SENTENCE_END.finditer(text)
        if text[match.start()] != "."
        or _ENGLISH_ABBREVIATION.search(text, 0, match.start() + 1) is None
    )


class SherpaOnnxKokoroTTS:
    """Local English Kokoro synthesis through sherpa-onnx."""

    def __init__(
        self,
        model_directory: Path,
        *,
        default_voice_id: int = DEFAULT_KOKORO_VOICE_ID,
        speed: float = 1.0,
        num_threads: int = 2,
    ) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self._require_english_voice(default_voice_id)
        model = _one_of(
            model_directory / "model.int8.onnx",
            model_directory / "model.onnx",
        )
        voices = _required(model_directory / "voices.bin")
        tokens = _required(model_directory / "tokens.txt")
        data_dir = _required_directory(model_directory / "espeak-ng-data")
        lexicon = _one_of(*(model_directory / name for name in _ENGLISH_LEXICON_FILES))
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("text-to-speech requires Kinveil's voice extra") from exc

        kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(model),
            voices=str(voices),
            tokens=str(tokens),
            lexicon=str(lexicon),
            data_dir=str(data_dir),
        )
        model_config = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=kokoro,
            num_threads=num_threads,
            provider="cpu",
        )
        config = sherpa_onnx.OfflineTtsConfig(model=model_config)
        self._tts = sherpa_onnx.OfflineTts(config)
        self.default_voice_id = default_voice_id
        self.speed = speed

    @property
    def num_voices(self) -> int:
        return int(self._tts.num_speakers)

    def synthesize(self, text: str, voice: str | None = None) -> SynthesizedSpeech:
        content = text.strip()
        if not content:
            raise ValueError("text must not be empty")
        voice_id = self.default_voice_id if voice is None else _parse_voice_id(voice)
        self._require_english_voice(voice_id)
        if voice_id >= self.num_voices:
            raise ValueError(f"voice ID {voice_id} is unavailable in this Kokoro model")
        generated = self._tts.generate(content, sid=voice_id, speed=self.speed)
        sample_rate = int(generated.sample_rate)
        return SynthesizedSpeech(
            _encode_pcm16_wav(generated.samples, sample_rate),
            "audio/wav",
            sample_rate,
        )

    @staticmethod
    def _require_english_voice(voice_id: int) -> None:
        if voice_id not in KOKORO_ENGLISH_VOICE_IDS:
            raise ValueError(f"choose an English Kokoro voice ID from 0 through 27, got {voice_id}")


def install_kokoro_model(
    directory: Path,
    *,
    accept_model_license: bool,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Install the hash-pinned Kokoro multilingual archive with safe extraction."""
    if not accept_model_license:
        raise ValueError("Kokoro model license must be explicitly accepted")
    if _kokoro_model_complete(directory):
        return directory
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent)
    )
    archive_path = temporary_root / KOKORO_ARCHIVE_NAME
    try:
        (downloader or _download_kokoro)(KOKORO_DOWNLOAD_URL, archive_path)
        actual_hash = _sha256(archive_path)
        if actual_hash != KOKORO_ARCHIVE_SHA256:
            raise ValueError(
                f"hash mismatch for {KOKORO_ARCHIVE_NAME}: "
                f"expected {KOKORO_ARCHIVE_SHA256}, got {actual_hash}"
            )
        extracted = temporary_root / "extracted"
        extracted.mkdir()
        with tarfile.open(archive_path, "r:bz2") as bundle:
            _safely_extract_archive(bundle, extracted)
        candidate = extracted / directory.name
        if not candidate.is_dir():
            candidates = [path for path in extracted.iterdir() if path.is_dir()]
            if len(candidates) != 1:
                raise ValueError("Kokoro archive has an unexpected directory layout")
            candidate = candidates[0]
        if not _kokoro_model_complete(candidate):
            raise ValueError("Kokoro archive is missing required runtime files")
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(candidate, directory)
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)
    return directory


def _parse_voice_id(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"voice must be a numeric Kokoro speaker ID, got {value!r}") from exc


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if waveform.size == 0 or not np.all(np.isfinite(waveform)):
        raise ValueError("generated samples must be finite and non-empty")
    pcm = np.rint(np.clip(waveform, -1.0, 1.0) * 32767.0).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()


def _decode_pcm_wav(audio: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio), "rb") as wav:
        if wav.getnchannels() != 1:
            raise ValueError("speaker playback requires mono WAV audio")
        if wav.getsampwidth() != 2:
            raise ValueError("speaker playback requires PCM16 WAV audio")
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate


def split_for_speech(text: str, *, maximum_characters: int = 120) -> tuple[str, ...]:
    if maximum_characters <= 0:
        raise ValueError("maximum_characters must be positive")
    content = normalize_for_speech(text)
    if not content:
        return ()
    boundaries = (0, *_sentence_boundaries(content), len(content))
    chunks: list[str] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        remaining = content[start:end].strip()
        while len(remaining) > maximum_characters:
            boundary = max(
                remaining.rfind(marker, 0, maximum_characters + 1)
                for marker in ("，", ",", "、", " ")
            )
            if boundary < maximum_characters // 2:
                boundary = maximum_characters
            else:
                boundary += 1
            chunks.append(remaining[:boundary].strip())
            remaining = remaining[boundary:].strip()
        if remaining:
            chunks.append(remaining)
    return tuple(chunks)


def normalize_for_speech(text: str) -> str:
    content = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    content = re.sub(r"`([^`]+)`", r"\1", content)
    content = re.sub(r"!\[[^]]*]\([^)]+\)", " ", content)
    content = re.sub(r"\[([^]]+)]\([^)]+\)", r"\1", content)
    content = re.sub(r"https?://\S+", " ", content)
    content = re.sub(r"(?m)^\s{0,3}(?:#{1,6}|[-*+]\s)", "", content)
    content = re.sub(r"[*_~>]", "", content)
    content = re.sub(r"[ \t]+", " ", content)
    content = re.sub(r"\n{2,}", "\n", content)
    return content.strip()


def kokoro_model_license_summary() -> str:
    return f"Kokoro multilingual v1.0: {KOKORO_LICENSE} ({KOKORO_SOURCE_URL})"


def _kokoro_model_complete(directory: Path) -> bool:
    core_files_present = all(
        path.exists()
        for path in (
            directory / "voices.bin",
            directory / "tokens.txt",
            directory / "espeak-ng-data",
        )
    ) and any(
        path.is_file()
        for path in (directory / "model.int8.onnx", directory / "model.onnx")
    )
    lexicon_present = any(
        (directory / name).is_file() for name in _ENGLISH_LEXICON_FILES
    )
    return core_files_present and lexicon_present


def _download_kokoro(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "Kinveil/0.1"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safely_extract_archive(bundle: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in bundle.getmembers():
        target = (destination / member.name).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"unsafe archive path: {member.name}") from exc
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not member.isfile():
            raise ValueError(f"unsupported archive member: {member.name}")
        source = bundle.extractfile(member)
        if source is None:
            raise ValueError(f"could not extract archive member: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source, target.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)


def _required(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"required Kokoro model file not found: {path}")
    return path


def _required_directory(path: Path) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"required Kokoro model directory not found: {path}")
    return path


def _one_of(*paths: Path) -> Path:
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"none of the required Kokoro model files exist: {paths}")
