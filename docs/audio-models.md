# Local audio models and disk budget

Kinveil keeps optional audio capabilities separate so users do not have to
download every model. The sizes below are approximate extracted sizes and may
change slightly across filesystem formats.

| Capability | Default model | Runtime files used | Approximate size |
| --- | --- | ---: | ---: |
| Voice activity | Silero VAD | `silero-vad.onnx` | 0.6 MB |
| Voice identity | 3D-Speaker CAM++ | one ONNX file | 28.3 MB |
| Overlap detection | Pyannote Segmentation 3.0 | one ONNX file | 5.7 MB |
| Two-speaker separation | SpeechBrain SepFormer WHAM | inference checkpoints | 113 MB |
| Speech-to-text | Paraformer Chinese/English INT8 | model and tokens | 217 MB |
| Multilingual STT fallback | Whisper Small multilingual INT8 | encoder, decoder, tokens | 375 MB |
| Text-to-speech | Kokoro multi-lang v1.0 | model, voices, lexicons | about 350 MB |

The default setup downloads Paraformer's INT8 model and token file instead of
Whisper, plus the Kokoro multilingual TTS package. These files are checked
against fixed SHA-256 hashes. Existing Whisper installations remain supported
through `--whisper-model-dir` for languages outside Chinese and English.

SepFormer is included by `download_models.sh` and additionally needs SpeechBrain,
PyTorch, and torchaudio. Install `.[separation]` before running that script. Their
installed footprint depends on platform and what is already present; allow
roughly another 0.5–1.5 GB. The SpeechBrain downloader can also leave a second
copy in the Hugging Face cache.

All SepFormer inference is local after this one-time download. Kinveil applies
it to overlapping three-second windows, stabilizes the two output lanes, then
runs voice identity and Paraformer independently for each lane.

## Text-to-speech output

The `SherpaOnnxKokoroTTS` adapter accepts a local Kokoro Chinese/English model
directory and produces mono PCM16 WAV bytes. No generated audio is persisted by
the adapter itself. Install the pinned model package with explicit license
acceptance:

```bash
kinveil tts setup-model --accept-model-license
```

The CLI can explicitly save one result:

```bash
kinveil tts synthesize "你好，我是 Kinveil。" \
  --model-dir /path/to/kokoro-multi-lang-v1_0 \
  --voice-id 47 \
  --output ./reply.wav
```

Kokoro v1.0 contains 53 speaker styles. IDs 45–48 are Chinese female styles
and IDs 49–52 are Chinese male styles. English and mixed Chinese-English input
are supported. The default Kinveil voice ID is 48.

The live conversation output path is:

```text
LLM response text
  -> sentence queue
  -> Kokoro synthesis worker
  -> interruptible short PCM chunks
  -> speaker playback
```

Playback runs outside microphone capture and signals an `assistant-is-speaking`
state. VAD remains active during playback, but assistant audio segments are not
sent to voice identity or ASR. Synchronized visible mouth motion confirms a real
user interruption, stops playback, invalidates the old reply, and restores
normal audio processing. New replies supersede any queued older reply.

## Primary runtime command

`kinveil start` is the combined production entry point for camera, microphone,
and local spoken replies. Paraformer runs rolling best-effort recognition while
speech is active and emits `partial` or `stable` hypotheses approximately every
800 ms. `kinveil start --debug` prints those hypotheses and the attributed
`final` turn to the console. Debug transcription remains local and is not
persisted; only `final` text is eligible for chat and memory processing.

The rolling buffer includes about 300 ms of pre-roll and keeps at most six
seconds for ordinary ASR. Overlapped-speech previews cap SepFormer input at the
newest three seconds. Preview work uses a one-item latest-value queue, so a slow
inference is followed by the newest window rather than an accumulated backlog.
Use `--no-streaming-preview` to retain final-only recognition.

The live Silero VAD accepts speech activity from 250 ms upward so ordinary short
phrases are still passed to the recognizer, and keeps pauses shorter than 800 ms inside
one utterance to reduce truncated sentences. This only controls audio
segmentation; it does not relax face, lip-motion, or voice-identity agreement
rules.
