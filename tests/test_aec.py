from __future__ import annotations

import platform
from pathlib import Path

import numpy as np
import pytest

from kinveil.audio.aec import (
    AECUnavailableError,
    WEBRTC_APM_VERSION,
    aec_runtime_complete,
    install_webrtc_aec3,
)
from kinveil.audio.pcm import resample_mono
from kinveil.cli import build_parser


def test_render_reference_is_resampled_to_aec_rate() -> None:
    source = np.linspace(-1.0, 1.0, 240, dtype=np.float32)

    result = resample_mono(source, 24_000, 16_000)

    assert result.shape == (160,)
    assert result.dtype == np.float32
    assert result[0] == pytest.approx(-1.0)


def test_aec_runtime_requires_wrapper_dependency_and_version(tmp_path: Path) -> None:
    runtime = tmp_path / "aec"
    runtime.mkdir()
    (runtime / "libkinveil_aec.dylib").touch()

    assert not aec_runtime_complete(runtime)

    (runtime / "libwebrtc-audio-processing-3.1.dylib").touch()
    (runtime / "VERSION").write_text(f"{WEBRTC_APM_VERSION}\n")
    assert aec_runtime_complete(runtime) is (platform.system() == "Darwin")


def test_aec_cli_exposes_setup_status_and_delay() -> None:
    setup = build_parser().parse_args(["aec", "setup"])
    status = build_parser().parse_args(["aec", "status"])
    start = build_parser().parse_args(["start", "--aec-delay-ms", "75"])

    assert setup.aec_command == "setup"
    assert status.aec_command == "status"
    assert start.aec_delay_ms == 75
    assert not start.no_aec


def test_aec_installer_rejects_unsupported_platform(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("platform.system", lambda: "Plan9")

    with pytest.raises(AECUnavailableError, match="currently supports macOS"):
        install_webrtc_aec3(tmp_path / "aec")
