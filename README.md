# Kinveil

> One AI. Many relationships. Private by design.

Kinveil is a local-first, face- and voice-aware AI assistant for shared spaces. It recognizes enrolled people, keeps identity-scoped memories separate, and provides modular speech, language-model, permission, and tool runtimes.

See [MODELS.md](MODELS.md) for the complete model manifest, download methods, disk usage, storage locations, and license notes.

The project is in its first development stage. The application architecture is scaffolded and the face identity module is the first implemented vertical slice.

## Why face embeddings instead of training a new CNN

Kinveil does **not** mix enrollment videos with a public face dataset and retrain a classifier for every person. It uses a pretrained face-recognition network to produce embeddings, then stores several high-quality, varied embeddings for each enrolled person.

This design:

- enrolls a new person without retraining;
- works with a short consented video;
- avoids downloading a large biometric dataset;
- supports incremental deletion and re-enrollment;
- separates model training from private identity data;
- can reject unknown or ambiguous faces.

The current production backend adapter targets InsightFace through ONNX Runtime. The core pipeline is backend-independent and tested with deterministic fake embeddings.

## Architecture

```text
Camera / microphone
        |
        v
Perception
  face identity ---- emotion signals
        |                  |
        +--------+---------+
                 v
         Session identity
                 |
                 v
          Memory firewall
                 |
                 v
     Intent -> LLM -> permissions -> tools
                 |
                 v
            Text to speech
```

```text
src/kinveil/
├── app/           application composition
├── audio/         speech, voice identity, and text-to-speech contracts
├── emotion/       multimodal emotion-signal contracts
├── intent/        intent classification contracts
├── llm/           provider-neutral LLM contracts
├── memory/        identity-scoped memory contracts
├── permissions/   action authorization contracts
├── tools/         typed tool registry
└── vision/face/   enrollment, storage, and recognition
```

See [docs/memory.md](docs/memory.md) for the identity-scoped background memory,
consent, review, and retrieval design.

## Development setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

Install the optional face backend:

```bash
python -m pip install -e '.[face]'
```

InsightFace downloads model weights on first use. Review its model licensing before commercial distribution.

## Face enrollment

Record a short video while slowly turning left, right, up, and down. Good lighting and a single face in frame produce the best enrollment.

```bash
kinveil faces enroll-video \
  --name Alice \
  --video ./alice-enrollment.mp4 \
  --consent
```

List enrolled identities:

```bash
kinveil faces list
```

Recognize faces from one image:

```bash
kinveil faces recognize-image ./photo.jpg
```

Delete an identity and all associated embeddings:

```bash
kinveil faces delete PERSON_ID
```

By default the identity database is stored under the platform data directory. Override it with `KINVEIL_DATA_DIR`.

## Privacy and security status

- Enrollment requires an explicit `--consent` acknowledgement.
- Enrollment videos are read in place and are not copied into Kinveil storage.
- The store contains biometric embeddings and must be treated as sensitive data.
- Unknown faces enter a local least-recently-seen cache capped at 10 identities;
  raw frames, names, and conversation memories are not stored in that cache.
- Database encryption and liveness detection are not implemented yet.
- Face identity is for personalization, not authentication or access control.
- Unknown and ambiguous matches are rejected rather than guessed.

See [docs/face-recognition.md](docs/face-recognition.md) for the design and limitations.
See [docs/product.md](docs/product.md) for the anonymous-first identity,
consent, presence, and memory behavior.

## Voice identity foundation

Kinveil can build temporary `Speaker A`, `Speaker B`, ... tracks from naturally
spoken, single-speaker audio segments. Nothing has to be recorded in advance.
Before consent, those tracks and embeddings live only in memory. In the combined
session, one startup permission covers local sensing and bounded voice-template
storage for people who were already approved for persistent recognition. After
three consistent face, lip-motion, and voice observations, the generic runtime
can bind the voice track to that person's stable ID. Future speech can then
resolve to the same person after a restart, and high-quality embeddings can
refresh a bounded pool of at most 24 templates.

The voice templates share the local identity database with face templates, but
voice consent and deletion are independent. Raw audio is never written by the
voice identity layer.

Install live voice dependencies and the pinned local models:

```bash
python -m pip install -e '.[voice]'
kinveil voices setup-models --accept-model-licenses
```

The setup command prints the third-party model licenses unless the acceptance
flag is present. It downloads the 3D-Speaker CAM++ embedding model, Silero VAD,
Pyannote Segmentation, Whisper Small for English and Paraformer for Mandarin. Every
archive and installed model file is checked against a fixed SHA-256 hash.

Listen without persisting unknown speakers:

```bash
kinveil voices watch
```

Inspect which people currently have persistent voice templates:

```bash
kinveil voices list
```

To offer enrollment for one existing person after their voice has appeared in
three speech segments, pass their stable ID:

```bash
kinveil voices watch --person-id PERSON_ID
```

Kinveil then asks for voice-biometric consent once. The default model download
also installs the Apache-2.0 SepFormer model used for simultaneous speech. Its
local PyTorch/SpeechBrain runtime must be installed first:

```bash
python -m pip install -e '.[separation]'
./download_models.sh
```

The narrower `kinveil voices setup-separation-model --accept-model-license`
command remains available when only the separator is missing.

See [docs/voice-identity.md](docs/voice-identity.md).

Run the combined camera and microphone session:

```bash
kinveil start
```

`kinveil start` is the primary application entry point. It opens the camera and
microphone together and runs face presence, voice identity, lip synchronization,
acoustic overlap detection, rolling transcription, final-turn confirmation, and
chat in one session.

The main window uses two equal square panels: the left panel keeps the live
camera and face labels visible, while the right panel shows a dense amber
voxel cube that rotates slowly around its vertical axis. Dark faces and luminous
bevels keep the individual cubes distinct. Small groups rise and fade gently while idle, then
swell and brighten more strongly in response to TTS audio. On macOS the window
draws at twice the pixel density for Retina displays. See the
[cube design reference](assets/concepts/kinveil-dense-cube.png).

The first launch opens a local setup window if no chat model is configured. The
model URL and parameters are saved under Kinveil's user-data directory in
`chat.sqlite3`. The API key is encrypted there with AES-256-GCM using a key
derived from the user's master password with Scrypt. Only a random salt and an
irreversible password verifier are stored; the master password is never saved,
and the API key is decrypted only in process memory after unlock. This local
database is outside the repository and restricted to the current OS user where
supported, so none of the settings are committed to Git. The same storage works
on macOS, Windows, and Linux. Losing the master password requires entering the
API configuration again. The older
`kinveil session watch` command remains available as a compatibility alias.

The master password must contain at least eight characters. Kinveil uses a
graphical password prompt when Tk is available and falls back to hidden terminal
input on headless systems, keeping the setup flow portable across desktop and
server Python installations.

The chat endpoint must implement the OpenAI-compatible `chat/completions` API.
Settings can be changed or checked independently:

```bash
kinveil chat configure
kinveil chat status
kinveil chat test
```

Final attributed user turns are sent to the model on a background queue so a
network request cannot block camera or microphone processing. Confirmed people
receive only their own bounded memory context; unknown or conflicting speakers
receive neither persistent personal memory nor retained chat history. Replies
appear in the terminal and are spoken locally when TTS is enabled.

To additionally transcribe recognized speech and print speaker-attributed text
to the terminal, use:

```bash
kinveil start --debug
```

`kinveil start` runs Whisper Small in English transcription mode, prints the assistant
reply, and speaks it through the local English Kokoro voice. `--debug` adds
speaker-attributed transcription diagnostics. Use `--no-tts` for text-only
output. `./download_models.sh` and
`kinveil voices setup-models --accept-model-licenses` install the English and
Chinese ASR models. To install just those two models, use
`kinveil voices setup-asr-models --accept-model-licenses`.

To use the previously tested Paraformer for Mandarin and mixed Chinese/English
speech, run `kinveil start --debug --asr-language zh`. This option selects only
the recognizer. Replies and speech output are still in English. To load an
existing custom model directory, use `--paraformer-model-dir PATH`,
`--whisper-model-dir PATH`, or `--zipformer-model-dir PATH`.

Whisper produces a final transcript after each speech segment. Optional
Zipformer and Paraformer produce best-effort `partial` and `stable` hypotheses
about every 800 ms while the user is speaking. These previews are displayed or
printed but never sent to the LLM, stored as memory, or used to update a voice
identity. Only the attributed `final` turn enters chat. Pass
`--no-streaming-preview` to disable rolling recognition.

To test spoken replies from typed prompts, use:

```bash
kinveil start --debug --text-input
```

Type a message and press Enter. Kinveil prints and speaks its reply with the
configured chat model, local English TTS and selected output device. The next prompt
appears when playback finishes. Use `/quit`, Ctrl+D or Ctrl+C to leave. This
mode skips the camera and microphone and keeps chat history only for that run.
The usual `--tts-voice-id`, `--tts-speed` and `--output-device` options still apply.

This session prefers synchronized visible mouth motion and requires a known
voice to agree with a visible recognized face. Explicit face/voice identity
conflicts remain rejected. When no matching mouth is visible, however, a
separated source keeps an audio-only `person:<id>` or transient
`speaker:<track-id>` identity. This lets an off-camera participant remain a
distinct speaker without pretending that a face was observed. When multiple
mouths move, a separated persistent voice is accepted only if exactly one
moving face has the same stable identity.
When startup voice-template storage was allowed, three consistent multimodal
observations automatically enroll at least two high-quality voice embeddings;
the rule is identical for every enrolled person and contains no name-specific
behavior.

Before extracting a voice embedding, the combined session runs acoustic
overlapped-speech detection. Pyannote's seven-class powerset output distinguishes
silence, one active speaker, and two active speakers per time frame. At least
150 ms of overlap and 5% of speech frames must agree before SepFormer separates
the segment into at most two sources. Long segments are processed in overlapping
three-second windows; source order is aligned between windows so Speaker A and
Speaker B do not swap lanes. Each source receives its own voice track, local ASR
result, and user-turn state. Separated audio is never allowed to refresh a
persistent voice-template pool, preventing model artifacts from contaminating
long-term identity data. Without the separator, overlap safely falls back to
`Unknown speaker`.

During speech, rolling ASR keeps at most six seconds of recent audio. Ordinary
single-speaker previews use that window directly. If acoustic overlap is
detected, only the newest three seconds are passed through SepFormer so preview
work remains bounded; stale queued previews are replaced by the newest one and
completed VAD segments always have processing priority.

Optional local speech-to-text can run after identity attribution. Download and
extract a sherpa-onnx multilingual Whisper model, then pass its directory:

```bash
kinveil session watch --whisper-model-dir /path/to/sherpa-onnx-whisper-small
```

The int8 Whisper Small encoder, decoder, and token file use roughly 375 MB.
Transcripts remain in memory and appear as `Person: text`; this layer does not
write raw audio or transcripts to disk.

Install the hash-pinned Apache-2.0 Chinese/English Kokoro model once:

```bash
kinveil tts setup-model --accept-model-license
```

On macOS, install the hash-pinned WebRTC AEC3 runtime once to support true
full-duplex interruption without feeding Kinveil's own speaker output back into
ASR:

```bash
kinveil aec setup
kinveil aec status
```

`kinveil start` requests English replies and streams complete sentences into a
background TTS worker. Kokoro uses American English voice 3 by default.
When AEC3 is installed, the exact TTS PCM is supplied as the render reference
and cleaned microphone PCM reaches Silero VAD and ASR. Mouth motion and recent
text matching remain additional safeguards. A standalone WAV can still be
generated with:

```bash
kinveil tts synthesize "Hi, I am Kinveil. How can I help?" \
  --model-dir /path/to/kokoro-multi-lang-v1_0 \
  --output ./reply.wav
```

See [docs/audio-models.md](docs/audio-models.md) for model sizes, storage
tradeoffs, playback, and interruption behavior. See [docs/aec.md](docs/aec.md)
for the AEC3 signal path, runtime files, and delay tuning.

## Continuous presence prototype

Kinveil can keep a camera preview open and periodically resolve every visible
face. Unknown visitors receive stable local labels backed by a cache of the 10
most recently seen unknown faces:

    kinveil faces watch

Kinveil uses one startup prompt that clearly covers camera access, local face
analysis, and the bounded unknown-face cache before initializing the model or camera.
Press q or Escape to stop. Automated development sessions can acknowledge this
prompt with `--allow-camera-processing`; the two older allow flags remain
compatible when supplied together.

An unknown visitor is added automatically to the 10-person least-recently-seen
cache, allowing `Visitor A` to leave and return without becoming a new visitor.
The eleventh unknown visitor evicts the one seen least recently. This cache does
not create a named profile or grant access to memories. During a real chat,
Kinveil may offer formal enrollment only after an explicit save request, a self
introduction, or at least three meaningful attributed turns. The LLM creates a
confirmation request through a guarded identity tool; only a clear affirmative
answer promotes the visitor to an unlimited formal identity. A promoted visitor
can receive an anonymous local alias or a separately confirmed name. Kinveil
continuously refreshes only sufficiently confident, high-quality templates. It
stores at most 24 templates per person and at most 8 per coarse pose bucket
(`front`, `left`, `right`, `up`, `down`, or `unknown`), pruning redundant
samples instead of growing the database without limit. Raw camera frames are
not stored.

A persistent identity may initially have no name. Once a conversationally
discovered name has been confirmed, save it independently of the face identity:

    kinveil faces name PERSON_ID Alice --confirmed

Biometric consent and all stored face templates can be revoked without silently
deleting unrelated memories:

    kinveil faces revoke-biometrics PERSON_ID

## Roadmap

1. Face enrollment and recognition.
2. Live camera tracking and explicit active-person sessions.
3. Live voice identity, local speech recognition, and synthesis.
4. Identity-scoped memories with private/shared visibility.
5. LLM and intent routing.
6. Permission-gated skills and tools.
7. Original point-cloud face UI.

## License

No license has been selected yet. Do not assume redistribution rights until a license file is added.
