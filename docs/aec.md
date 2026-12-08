# WebRTC AEC3 integration

Kinveil uses WebRTC Audio Processing Module AEC3 to remove its own TTS playback
from microphone input before Silero VAD, ASR, speaker identity, and lip fusion.
All processing remains local.

## Signal path

```text
TTS PCM ──┬──> sounddevice output ──> speaker
          └──> AEC3 render reference

microphone PCM ──> AEC3 capture processing ──> Silero VAD ──> ASR
```

The adapter resamples Kokoro's 24 kHz mono output to the 16 kHz microphone
pipeline and processes capture audio in the 10 ms frames required by WebRTC.
The existing audiovisual attribution and recent-text echo checks remain as
defense in depth, but playback gating is disabled when AEC3 is active so real
barge-in remains possible.

## Installation

```bash
kinveil aec setup
kinveil aec status
kinveil start --debug
```

The current installer supports Apple Silicon and Intel macOS 12+. It downloads
the pinned WebRTC M155 Audio Processing package, verifies its SHA-256 digest,
and compiles Kinveil's small C ABI adapter locally. Windows and Linux use the
same adapter design but still need packaging and CI artifacts.

The default estimated playback-to-capture delay is 60 ms. It can be tuned:

```bash
kinveil start --debug --aec-delay-ms 80
```

Use `--no-aec` only for diagnosis or when the native runtime is unavailable.

## Runtime files and licensing

The native runtime is stored under Kinveil's data directory:

```text
native/webrtc-aec3/
├── libkinveil_aec.dylib
├── libwebrtc-audio-processing-3.1.dylib
├── VERSION
└── licenses/
```

WebRTC Audio Processing is BSD-3-Clause and ships with its patent grant and
third-party notices. The installer preserves those files. The pinned package
is `m155.8059.4.0` from the standalone WebRTC APM distribution.
