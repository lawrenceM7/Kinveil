from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import threading
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Protocol
from urllib.request import Request, urlopen

import numpy as np

WEBRTC_APM_VERSION = "m155.8059.4.0"
WEBRTC_APM_LICENSE = "BSD-3-Clause"
WEBRTC_APM_RELEASE_URL = (
    "https://github.com/Sqhh99/webrtc-audio-processing/releases/download/"
    f"{WEBRTC_APM_VERSION}"
)
WEBRTC_APM_MACOS_ASSETS = {
    "arm64": (
        "webrtc-audio-processing.macos_arm64.tar.gz",
        "d4a04630fb9b37b2b3742200bbdb15f419013783b307287108589b8ba7b4768e",
    ),
    "x86_64": (
        "webrtc-audio-processing.macos_x86_64.tar.gz",
        "eedbfd23606523c4221c322d0ac4d43b6e96933d91d6045a73e49a6687130651",
    ),
}


class AECUnavailableError(RuntimeError):
    pass


class EchoCanceller(Protocol):
    def feed_render(self, samples: np.ndarray, sample_rate: int) -> None: ...

    def process_capture(self, samples: np.ndarray, sample_rate: int) -> np.ndarray: ...


class WebRTCAEC3:
    """Thread-safe 10 ms PCM adapter around WebRTC AudioProcessing AEC3."""

    def __init__(
        self,
        runtime_directory: Path,
        *,
        sample_rate: int = 16_000,
        delay_ms: int = 60,
    ) -> None:
        if sample_rate not in {16_000, 32_000, 48_000}:
            raise ValueError("AEC3 sample rate must be 16000, 32000, or 48000 Hz")
        if delay_ms < 0:
            raise ValueError("AEC3 delay cannot be negative")
        library_path = runtime_directory / _wrapper_library_name()
        if not library_path.is_file():
            raise AECUnavailableError(
                f"AEC3 runtime is missing at {runtime_directory}; run: kinveil aec setup"
            )
        self.sample_rate = sample_rate
        self.delay_ms = delay_ms
        self.frame_size = sample_rate // 100
        try:
            self._library = ctypes.CDLL(str(library_path))
        except OSError as exc:
            raise AECUnavailableError(f"could not load WebRTC AEC3: {exc}") from exc
        self._configure_library()
        self._handle = self._library.kinveil_aec_create(sample_rate)
        if not self._handle:
            raise AECUnavailableError("WebRTC AEC3 could not be initialized")
        self._render_buffer = np.empty(0, dtype=np.float32)
        self._lock = threading.Lock()

    def feed_render(self, samples: np.ndarray, sample_rate: int) -> None:
        waveform = _resample_mono(samples, sample_rate, self.sample_rate)
        if not waveform.size:
            return
        with self._lock:
            self._render_buffer = np.concatenate((self._render_buffer, waveform))
            while self._render_buffer.size >= self.frame_size:
                frame = self._render_buffer[: self.frame_size]
                self._render_buffer = self._render_buffer[self.frame_size :]
                pcm = _float_to_pcm16(frame)
                result = self._library.kinveil_aec_process_render(
                    self._handle,
                    pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    pcm.size,
                )
                if result != 0:
                    raise RuntimeError(f"WebRTC AEC3 render processing failed: {result}")

    def process_capture(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"capture sample rate must be {self.sample_rate} Hz, got {sample_rate}"
            )
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size % self.frame_size:
            raise ValueError("capture audio must contain complete 10 ms AEC3 frames")
        cleaned = np.empty_like(waveform)
        with self._lock:
            for offset in range(0, waveform.size, self.frame_size):
                pcm = _float_to_pcm16(waveform[offset : offset + self.frame_size])
                result = self._library.kinveil_aec_process_capture(
                    self._handle,
                    pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    pcm.size,
                    self.delay_ms,
                )
                if result != 0:
                    raise RuntimeError(f"WebRTC AEC3 capture processing failed: {result}")
                cleaned[offset : offset + self.frame_size] = pcm.astype(np.float32) / 32768.0
        return cleaned

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._library.kinveil_aec_destroy(self._handle)
                self._handle = None

    def _configure_library(self) -> None:
        self._library.kinveil_aec_create.argtypes = [ctypes.c_int]
        self._library.kinveil_aec_create.restype = ctypes.c_void_p
        self._library.kinveil_aec_destroy.argtypes = [ctypes.c_void_p]
        self._library.kinveil_aec_destroy.restype = None
        self._library.kinveil_aec_process_render.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_size_t,
        ]
        self._library.kinveil_aec_process_render.restype = ctypes.c_int
        self._library.kinveil_aec_process_capture.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self._library.kinveil_aec_process_capture.restype = ctypes.c_int

    def __enter__(self) -> WebRTCAEC3:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def install_webrtc_aec3(
    directory: Path,
    *,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Install and compile the hash-pinned WebRTC APM AEC3 adapter."""
    if platform.system() != "Darwin":
        raise AECUnavailableError("AEC3 setup currently supports macOS; Windows follows next")
    architecture = platform.machine().lower()
    try:
        archive_name, expected_hash = WEBRTC_APM_MACOS_ASSETS[architecture]
    except KeyError as exc:
        raise AECUnavailableError(f"unsupported macOS architecture: {architecture}") from exc
    if aec_runtime_complete(directory):
        return directory
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix="kinveil-aec3-", dir=directory.parent))
    archive = temporary_root / archive_name
    package = temporary_root / "package"
    install = temporary_root / "install"
    try:
        (downloader or _download)(f"{WEBRTC_APM_RELEASE_URL}/{archive_name}", archive)
        actual_hash = _sha256(archive)
        if actual_hash != expected_hash:
            raise ValueError(
                f"hash mismatch for {archive_name}: expected {expected_hash}, got {actual_hash}"
            )
        package.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            _safely_extract(bundle, package)
        install.mkdir()
        _build_macos_wrapper(package, install)
        shutil.copytree(package / "licenses", install / "licenses")
        (install / "VERSION").write_text(f"{WEBRTC_APM_VERSION}\n", encoding="utf-8")
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(install, directory)
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)
    return directory


def aec_runtime_complete(directory: Path) -> bool:
    complete = all(
        path.is_file()
        for path in (
            directory / _wrapper_library_name(),
            directory / "libwebrtc-audio-processing-3.1.dylib",
            directory / "VERSION",
        )
    )
    if not complete:
        return False
    return (directory / "VERSION").read_text(encoding="utf-8").strip() == WEBRTC_APM_VERSION


def _build_macos_wrapper(package: Path, destination: Path) -> None:
    dependency = package / "lib" / "libwebrtc-audio-processing-3.1.dylib"
    installed_dependency = destination / dependency.name
    shutil.copy2(dependency, installed_dependency)
    subprocess.run(
        [
            "install_name_tool",
            "-id",
            f"@rpath/{dependency.name}",
            str(installed_dependency),
        ],
        check=True,
    )
    source = Path(str(files("kinveil.audio").joinpath("native/kinveil_aec.cpp")))
    output = destination / _wrapper_library_name()
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-dynamiclib",
            "-DWEBRTC_LIBRARY_IMPL",
            "-DWEBRTC_POSIX",
            str(source),
            f"-I{package / 'include'}",
            f"-I{package / 'include' / 'webrtc-audio-processing-3'}",
            str(installed_dependency),
            "-Wl,-rpath,@loader_path",
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run(
        ["install_name_tool", "-id", f"@rpath/{output.name}", str(output)],
        check=True,
    )


def _wrapper_library_name() -> str:
    return "libkinveil_aec.dylib" if platform.system() == "Darwin" else "kinveil_aec.dll"


def _float_to_pcm16(samples: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.ascontiguousarray(np.round(clipped * 32767.0), dtype=np.int16)


def _resample_mono(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if not waveform.size or source_rate == target_rate:
        return waveform.copy()
    target_size = max(1, round(waveform.size * target_rate / source_rate))
    source_positions = np.arange(waveform.size, dtype=np.float64)
    target_positions = np.arange(target_size, dtype=np.float64) * source_rate / target_rate
    return np.interp(target_positions, source_positions, waveform).astype(np.float32)


def _download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "Kinveil/0.1"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safely_extract(bundle: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in bundle.getmembers():
        target = (destination / member.name).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"unsafe archive path: {member.name}") from exc
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.issym():
            continue
        elif member.isfile():
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"could not extract archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
        else:
            raise ValueError(f"unsupported archive member: {member.name}")
