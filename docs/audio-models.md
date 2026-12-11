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
| Default speech-to-text | Whisper Small INT8 in English mode | encoder, decoder, tokens | 375 MB |
| Mandarin or mixed Chinese/English speech-to-text | Paraformer Chinese/English INT8 | model and tokens | 217 MB |
| Optional English speech-to-text with rolling previews | Zipformer English INT8 | encoder, decoder, joiner, tokens | 71 MB |
| Text-to-speech | Kokoro multi-lang v1.0 | model, voices, lexicons | about 350 MB |

`download_models.sh` installs both ASR models and the Kokoro multilingual TTS
package. `kinveil voices setup-asr-models --accept-model-licenses` installs just
the two ASR models. The ASR files are checked against fixed SHA-256 hashes.
Existing Whisper installations remain supported through `--whisper-model-dir`.

SepFormer is included by `download_models.sh` and additionally needs SpeechBrain,
PyTorch, and torchaudio. Install `.[separation]` before running that script. Their
installed footprint depends on platform and what is already present; allow
roughly another 0.5–1.5 GB. The SpeechBrain downloader can also leave a second
copy in the Hugging Face cache.

All SepFormer inference is local after this one-time download. Kinveil applies
it to overlapping three-second windows, stabilizes the two output lanes, then
runs voice identity and the selected recognizer independently for each lane.

## Text-to-speech output

The `SherpaOnnxKokoroTTS` adapter uses the English lexicon of a local Kokoro model
directory and produces mono PCM16 WAV bytes. No generated audio is persisted by
the adapter itself. Install the pinned model package with explicit license
acceptance:

```bash
kinveil tts setup-model --accept-model-license
```

The CLI can explicitly save one result:

```bash
kinveil tts synthesize "Hi, I am Kinveil. How can I help?" \
  --model-dir /path/to/kokoro-multi-lang-v1_0 \
  --output ./reply.wav
```

The default Kinveil voice is Kokoro ID 3 (`af_heart`, American English). Kinveil
accepts English voice IDs 0–27 for speech output.

The live conversation output path is:

```text
LLM response text
  -> sentence queue
  -> Kokoro synthesis worker (prepares upcoming sentences)
  -> playback worker with interruptible short PCM chunks
  -> speaker playback
```

Playback runs outside microphone capture. During playback and its echo tail,
Kinveil requires visible mouth motion from the current speech interval before
forwarding audio to speaker recognition or ASR. This gate also runs with AEC3
enabled. Audio-only speakers can still take turns outside the playback window.
A confirmed interruption stops playback and clears queued replies. When
multiple replies are ready for playback, Kinveil plays them in chat order.

## Primary runtime command

`kinveil start` is the combined production entry point for camera, microphone,
and local spoken replies. It defaults to Whisper Small in English mode, which
produces a final transcript after each speech segment. Pass `--asr-language zh`
for Mandarin/English Paraformer or `--zipformer-model-dir PATH` for optional
English Zipformer. Those models can emit rolling `partial` or `stable`
hypotheses approximately every 800 ms. `kinveil start --debug` prints
those hypotheses and the attributed `final` turn. Debug transcription remains
local and is not persisted; only `final` text is eligible for chat and memory processing.
The turn manager measures from the last speech detected by VAD and waits about
650 ms past a complete phrase or about 1.35 s
when the text suggests another phrase is coming. If audio captured within the
continuation window is still being transcribed, Kinveil waits for its result
before deciding whether to submit a turn. Adjacent segments from the same
speaker can become one LLM request.

The rolling buffer includes about 300 ms of pre-roll and keeps at most six
seconds for ordinary ASR. Overlapped-speech previews cap SepFormer input at the
newest three seconds. Preview work uses a one-item latest-value queue, so a slow
inference is followed by the newest window rather than an accumulated backlog.
Use `--no-streaming-preview` to retain final-only recognition.

In the combined session, Silero VAD accepts speech activity from 250 ms upward
and can close an audio segment after about 450 ms of silence. The separate turn
manager groups these segments after speaker attribution.
