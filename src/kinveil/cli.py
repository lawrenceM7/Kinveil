from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from time import monotonic

import numpy as np

from kinveil.app import AppContainer
from kinveil.audio import (
    AudioTranscriber,
    WebRTCAEC3,
    aec_runtime_complete,
    SherpaOnnxKokoroTTS,
    SherpaOnnxParaformerTranscriber,
    SherpaOnnxWhisperTranscriber,
    SherpaOnnxZipformerTranscriber,
    SoundDeviceAudioPlayer,
    SpeechOutputManager,
    SpeechOutputState,
    Transcript,
    install_kokoro_model,
    install_webrtc_aec3,
    kokoro_model_license_summary,
)
from kinveil.audio.tts import DEFAULT_KOKORO_VOICE_ID, KOKORO_ENGLISH_VOICE_IDS
from kinveil.audio.voice import (
    ActiveSpeakerResult,
    AdaptivePauseSegmenter,
    AudioVisualSessionRunner,
    ContinuousSpeechSeparator,
    MicrophoneVoiceRunner,
    PyannoteOverlapDetector,
    SherpaOnnxVoiceBackend,
    SherpaVadSegmenter,
    SpeakerTrackSnapshot,
    SpeechBrainSepFormerSeparator,
    StreamingTranscriptUpdate,
    TranscriptPhase,
    VoiceIdentityEngine,
    UserTurn,
    install_default_voice_models,
    install_paraformer_model,
    install_sepformer_model,
    install_whisper_model,
    voice_model_license_summary,
)
from kinveil.core import Settings
from kinveil.llm import (
    BackgroundChatRunner,
    ChatConfigStore,
    ChatConnectionError,
    ChatMessage,
    ChatSession,
    ChatSetupCancelledError,
    ContextOverflowError,
    EncryptedSQLiteSecretStore,
    LLMRequest,
    OpenAICompatibleLanguageModel,
    ensure_chat_setup,
    prepare_session_chat,
    unlock_chat_secrets,
)
from kinveil.tools import IdentityToolService
from kinveil.ui import AssistantAudioMeter
from kinveil.vision.face import (
    CameraPresenceRunner,
    FaceEnrollment,
    FaceRecognizer,
    InsightFaceBackend,
    Person,
    PresenceEngine,
    PresencePermissions,
)
from kinveil.vision.face.service import recognize_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kinveil", description="Local-first personal AI")
    parser.add_argument("--data-dir", type=Path, help="override Kinveil's local data directory")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start Kinveil with camera and microphone")
    _add_session_arguments(start, include_debug=True)

    chat = commands.add_parser("chat", help="configure and test the chat model")
    chat_commands = chat.add_subparsers(dest="chat_command", required=True)
    chat_commands.add_parser("configure", help="open the local chat model setup window")
    chat_commands.add_parser("status", help="show the active model without revealing its key")
    chat_commands.add_parser("test", help="send a small connectivity test")

    tts = commands.add_parser("tts", help="synthesize speech locally")
    tts_commands = tts.add_subparsers(dest="tts_command", required=True)
    synthesize = tts_commands.add_parser("synthesize", help="convert text to a local WAV file")
    synthesize.add_argument("text", help="text to speak")
    synthesize.add_argument("--output", type=Path, required=True, help="output WAV path")
    synthesize.add_argument("--model-dir", type=Path, help="Kokoro model directory")
    synthesize.add_argument(
        "--voice-id",
        type=int,
        default=DEFAULT_KOKORO_VOICE_ID,
        choices=KOKORO_ENGLISH_VOICE_IDS,
        metavar="ENGLISH_ID",
        help="English Kokoro voice ID (0–27, default: 3)",
    )
    synthesize.add_argument("--speed", type=float, default=1.0)
    tts_setup = tts_commands.add_parser(
        "setup-model", help="download the pinned multilingual Kokoro model"
    )
    tts_setup.add_argument(
        "--accept-model-license",
        action="store_true",
        help="accept the Apache-2.0 Kokoro model package license",
    )

    aec = commands.add_parser("aec", help="manage local WebRTC AEC3 echo cancellation")
    aec_commands = aec.add_subparsers(dest="aec_command", required=True)
    aec_commands.add_parser("setup", help="install the native WebRTC AEC3 runtime")
    aec_commands.add_parser("status", help="show whether WebRTC AEC3 is installed")

    faces = commands.add_parser("faces", help="manage local face identities")
    face_commands = faces.add_subparsers(dest="face_command", required=True)

    enroll = face_commands.add_parser("enroll-video", help="enroll one consenting person")
    enroll.add_argument("--name", required=True)
    enroll.add_argument("--video", required=True, type=Path)
    enroll.add_argument("--consent", action="store_true", help="confirm the subject consented")

    face_commands.add_parser("list", help="list enrolled people")
    recognize = face_commands.add_parser("recognize-image", help="identify faces in one image")
    recognize.add_argument("image", type=Path)
    delete = face_commands.add_parser("delete", help="delete a person and all face templates")
    delete.add_argument("person_id")
    name = face_commands.add_parser("name", help="confirm a display name for a person")
    name.add_argument("person_id")
    name.add_argument("display_name")
    name.add_argument("--confirmed", action="store_true")
    revoke = face_commands.add_parser(
        "revoke-biometrics", help="delete face templates and revoke biometric consent"
    )
    revoke.add_argument("person_id")
    watch = face_commands.add_parser("watch", help="continuously notice people through the camera")
    watch.add_argument("--camera", type=int, default=0)
    watch.add_argument("--interval", type=float, default=0.5)
    watch.add_argument(
        "--allow-camera-processing",
        action="store_true",
        help="allow camera access and the bounded local cache of 10 unknown faces",
    )
    watch.add_argument("--allow-camera", action="store_true")
    watch.add_argument("--allow-transient-processing", action="store_true")

    voices = commands.add_parser("voices", help="recognize voices locally")
    voice_commands = voices.add_subparsers(dest="voice_command", required=True)
    voice_watch = voice_commands.add_parser(
        "watch", help="listen for natural speech and track speakers"
    )
    voice_watch.add_argument("--embedding-model", type=Path)
    voice_watch.add_argument("--vad-model", type=Path)
    voice_watch.add_argument("--device", help="microphone device index or name")
    voice_watch.add_argument(
        "--person-id",
        help="existing person to offer voice enrollment for after stable speech",
    )
    voice_watch.add_argument(
        "--allow-microphone-processing",
        action="store_true",
        help="allow local microphone capture and transient voice processing",
    )
    voice_revoke = voice_commands.add_parser(
        "revoke", help="delete one person's stored voice templates"
    )
    voice_revoke.add_argument("person_id")
    voice_commands.add_parser("list", help="list voice consent and template counts")
    for command, help_text in (
        ("setup-models", "download pinned voice and English/Chinese transcription models"),
        ("setup-asr-models", "download only the English Whisper and Chinese Paraformer models"),
    ):
        model_setup = voice_commands.add_parser(command, help=help_text)
        model_setup.add_argument(
            "--accept-model-licenses",
            action="store_true",
            help="accept the listed third-party model licenses",
        )
    separation_setup = voice_commands.add_parser(
        "setup-separation-model",
        help="download the optional two-speaker SepFormer model",
    )
    separation_setup.add_argument(
        "--accept-model-license",
        action="store_true",
        help="accept the Apache-2.0 SpeechBrain SepFormer model license",
    )

    session = commands.add_parser(
        "session", help="run combined face, lip-motion, and voice presence"
    )
    session_commands = session.add_subparsers(dest="session_command", required=True)
    session_watch = session_commands.add_parser(
        "watch", help="identify the active speaker with camera and microphone"
    )
    _add_session_arguments(session_watch, include_debug=False)
    return parser


def _add_session_arguments(parser: argparse.ArgumentParser, *, include_debug: bool) -> None:
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", help="microphone device index or name")
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--vad-model", type=Path)
    parser.add_argument("--overlap-model", type=Path)
    parser.add_argument(
        "--separation-model",
        type=Path,
        help="local SpeechBrain SepFormer model directory",
    )
    asr = parser.add_mutually_exclusive_group()
    asr.add_argument(
        "--asr-language",
        choices=("en", "zh"),
        help="use Whisper in English mode (default for start) or Chinese/English Paraformer",
    )
    asr.add_argument(
        "--paraformer-model-dir",
        type=Path,
        help="local sherpa-onnx Chinese/English Paraformer directory",
    )
    asr.add_argument(
        "--whisper-model-dir",
        type=Path,
        help="local sherpa-onnx Whisper directory",
    )
    asr.add_argument(
        "--zipformer-model-dir",
        type=Path,
        help="local sherpa-onnx English Zipformer directory for rolling previews",
    )
    parser.add_argument(
        "--transcription-language",
        default="",
        help="language code for a custom Whisper model",
    )
    parser.add_argument(
        "--no-streaming-preview",
        action="store_true",
        help="disable rolling partial/stable ASR transcription",
    )
    parser.add_argument("--output-device", help="speaker device index or name")
    parser.add_argument("--tts-model-dir", type=Path, help="local Kokoro model directory")
    parser.add_argument(
        "--tts-voice-id",
        type=int,
        default=DEFAULT_KOKORO_VOICE_ID,
        choices=KOKORO_ENGLISH_VOICE_IDS,
        metavar="ENGLISH_ID",
        help="English Kokoro voice ID (0–27, default: 3)",
    )
    parser.add_argument("--tts-speed", type=float, default=1.0)
    parser.add_argument(
        "--aec-delay-ms",
        type=int,
        default=60,
        help="estimated speaker-to-microphone delay for WebRTC AEC3",
    )
    parser.add_argument(
        "--no-aec",
        action="store_true",
        help="disable WebRTC AEC3 and use playback gating only",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="print chat replies without synthesizing or playing speech",
    )
    parser.add_argument(
        "--allow-local-sensing",
        action="store_true",
        help=(
            "allow camera/microphone processing and bounded voice-template enrollment "
            "for recognized people"
        ),
    )
    if include_debug:
        parser.add_argument(
            "--debug",
            action="store_true",
            help="transcribe recognized speech and print it to the console",
        )
        parser.add_argument(
            "--text-input",
            action="store_true",
            help="with --debug, type chat messages and hear the replies without camera or mic",
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "text_input", False):
        if not args.debug:
            parser.error("--text-input requires --debug")
        if args.no_tts:
            parser.error("--text-input requires TTS; remove --no-tts")
    settings = Settings.default()
    if args.data_dir:
        settings = Settings(data_dir=args.data_dir)
    if args.command == "aec":
        if args.aec_command == "setup":
            installed = install_webrtc_aec3(settings.aec_runtime_dir)
            print(f"Installed WebRTC AEC3 runtime: {installed}")
            return 0
        print(
            "WebRTC AEC3 is installed"
            if aec_runtime_complete(settings.aec_runtime_dir)
            else "WebRTC AEC3 is not installed; run: kinveil aec setup"
        )
        return 0
    if args.command == "chat":
        chat_configs = ChatConfigStore(settings.chat_database)
        secrets = EncryptedSQLiteSecretStore(settings.chat_database)
        if not unlock_chat_secrets(secrets, show_dialog=True):
            raise SystemExit("chat secrets remain locked")
        if args.chat_command == "configure":
            configured = ensure_chat_setup(
                chat_configs,
                secrets,
                show_dialog=True,
                force_dialog=True,
            )
            if configured is None:
                raise SystemExit("chat model setup was cancelled")
            print(f"Saved chat model: {configured.config.name} ({configured.config.model})")
            return 0
        configured = ensure_chat_setup(chat_configs, secrets, show_dialog=False)
        if configured is None:
            raise SystemExit("chat model is not configured; run: kinveil chat configure")
        if args.chat_command == "status":
            print(
                json.dumps(
                    {
                        "name": configured.config.name,
                        "model": configured.config.model,
                        "base_url": configured.config.base_url,
                        "api_key": "AES-256-GCM encrypted in local chat.sqlite3",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        response = OpenAICompatibleLanguageModel(
            configured.config, configured.api_key
        ).complete(LLMRequest((ChatMessage("user", "请只回复：连接成功"),)))
        print(response.text)
        return 0

    if args.command == "voices" and args.voice_command in {"setup-models", "setup-asr-models"}:
        all_voice_models = args.voice_command == "setup-models"
        if not args.accept_model_licenses:
            print(
                voice_model_license_summary() if all_voice_models
                else voice_model_license_summary(specs=(), archive_spec=None)
            )
            raise SystemExit("review the licenses, then rerun with --accept-model-licenses")
        if all_voice_models:
            for model in install_default_voice_models(
                settings.voice_model_dir, accept_model_licenses=True
            ):
                print(f"Installed {model}")
        for label, installer, directory in (
            ("Whisper Small", install_whisper_model, settings.voice_transcription_model_dir),
            ("Chinese Paraformer", install_paraformer_model, settings.voice_paraformer_model_dir),
        ):
            print(f"Checking or downloading {label}...", flush=True)
            print(f"Ready at {installer(directory, accept_model_license=True)}")
        return 0

    container = AppContainer.build(settings)

    if args.command == "tts":
        if args.tts_command == "setup-model":
            if not args.accept_model_license:
                print(kokoro_model_license_summary())
                raise SystemExit(
                    "review the license, then rerun with --accept-model-license"
                )
            installed = install_kokoro_model(
                settings.tts_model_dir,
                accept_model_license=True,
            )
            print(f"Installed {installed}")
            return 0
        model_directory = args.model_dir or settings.tts_model_dir
        if not model_directory.is_dir():
            raise SystemExit(
                "Kokoro model is missing; extract kokoro-multi-lang-v1_0 into "
                f"{model_directory} or pass --model-dir"
            )
        engine = SherpaOnnxKokoroTTS(
            model_directory,
            default_voice_id=args.voice_id,
            speed=args.speed,
        )
        speech = engine.synthesize(args.text)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(speech.audio)
        print(f"Saved {args.output} ({speech.sample_rate} Hz, voice {args.voice_id})")
        return 0

    if args.command in {"start", "session"}:
        configured = None
        if args.command == "start":
            try:
                configured = prepare_session_chat(container.chat_configs)
            except ChatSetupCancelledError as exc:
                raise SystemExit(str(exc)) from None
            if args.text_input:
                session = ChatSession(
                    OpenAICompatibleLanguageModel(configured.config, configured.api_key),
                    container.llm_context,
                    container.memories,
                )
                tts_model_directory = _resolve_tts_model_directory(args, settings.tts_model_dir)
                with _build_speech_output(args, tts_model_directory) as output:
                    return _run_text_debug(session, output)
        sensing_allowed = args.allow_local_sensing or _confirm(
            "Allow Kinveil to use the camera and microphone for local face, voice, "
            "and lip-motion analysis; keep the 10 most recent unknown face embeddings; "
            "and keep a bounded voice-template pool for approved identities? "
            "Raw media is not recorded"
        )
        if not sensing_allowed:
            raise SystemExit("camera and microphone processing were not granted")
        embedding_model = args.embedding_model or settings.voice_embedding_model
        vad_model = args.vad_model or settings.voice_vad_model
        overlap_model = args.overlap_model or settings.voice_overlap_model
        if not embedding_model.is_file() or not vad_model.is_file() or not overlap_model.is_file():
            raise SystemExit(
                "voice models are missing; run: kinveil voices setup-models --accept-model-licenses"
            )
        transcriber = _create_session_transcriber(args, settings)
        face_backend = InsightFaceBackend(settings.face_model, settings.detector_size)
        presence = PresenceEngine(
            face_backend,
            container.faces,
            PresencePermissions(True, True),
            identity_threshold=settings.face_threshold,
            identity_margin=settings.face_margin,
        )
        voice_backend = SherpaOnnxVoiceBackend(embedding_model)
        voice = VoiceIdentityEngine(voice_backend, container.voices)
        segmenter = SherpaVadSegmenter(vad_model, min_silence_seconds=0.45)
        overlap_detector = PyannoteOverlapDetector(overlap_model)
        separation_model = args.separation_model or settings.voice_separation_model_dir
        separator = (
            ContinuousSpeechSeparator(SpeechBrainSepFormerSeparator(separation_model))
            if (separation_model / "hyperparams.yaml").is_file()
            else None
        )
        debug = bool(getattr(args, "debug", False))
        if separator is None:
            print(
                "[multi-speaker] SepFormer is not installed; simultaneous speech "
                "will be detected but not transcribed. Run ./download_models.sh"
            )
        elif debug:
            print("[multi-speaker] local SepFormer two-speaker separation enabled")
        needs_transcription = args.command == "start" or debug
        device = int(args.device) if args.device and args.device.isdigit() else args.device
        speech_output = None
        echo_canceller = None
        assistant_audio_meter = AssistantAudioMeter()
        if configured is not None and not args.no_tts:
            tts_model_directory = _resolve_tts_model_directory(args, settings.tts_model_dir)
            if not args.no_aec and aec_runtime_complete(settings.aec_runtime_dir):
                echo_canceller = WebRTCAEC3(
                    settings.aec_runtime_dir,
                    sample_rate=segmenter.sample_rate,
                    delay_ms=args.aec_delay_ms,
                )
                if debug:
                    print(
                        f"[AEC3] enabled at {segmenter.sample_rate} Hz "
                        f"with {args.aec_delay_ms} ms delay"
                    )
            elif not args.no_aec:
                print("[AEC3] not installed; using playback echo gate")

            def handle_render_audio(samples: np.ndarray, sample_rate: int) -> None:
                assistant_audio_meter.observe(samples, sample_rate)
                if echo_canceller is not None:
                    echo_canceller.feed_render(samples, sample_rate)

            speech_output = _build_speech_output(
                args, tts_model_directory, on_render_audio=handle_render_audio
            )
        chat_runner = None
        speech_streams = {}
        if configured is not None:
            model = OpenAICompatibleLanguageModel(configured.config, configured.api_key)
            identity_tools = IdentityToolService(presence, container.faces)

            def handle_chat_delta(turn: UserTurn, delta: str) -> None:
                if speech_output is None:
                    return
                stream = speech_streams.get(id(turn))
                if stream is None:
                    stream = speech_output.open_stream(replace=False)
                    speech_streams[id(turn)] = stream
                stream.feed(delta)

            def handle_chat_response(turn: UserTurn, text: str) -> None:
                stream = speech_streams.pop(id(turn), None)
                if stream is not None:
                    stream.close()
                    _print_chat_response(turn, text)
                else:
                    _handle_chat_response(turn, text, speech_output)

            chat_runner = BackgroundChatRunner(
                ChatSession(
                    model,
                    container.llm_context,
                    container.memories,
                    tools=identity_tools.registry,
                    turn_context=identity_tools.prepare_turn,
                    available_tools=identity_tools.available_tool_names,
                    session_key=identity_tools.session_key,
                ),
                handle_chat_response,
                on_delta=handle_chat_delta,
            )

        def on_turn(turn: UserTurn) -> None:
            if speech_output is not None and speech_output.is_likely_echo(turn.text):
                if debug:
                    print(f"[echo suppressed] {turn.text}")
                return
            if debug:
                _print_debug_turn(turn)
            if chat_runner is not None:
                chat_runner.submit(turn)

        def on_user_speech_start() -> None:
            if chat_runner is not None:
                chat_runner.interrupt()
            if speech_output is not None:
                speech_output.interrupt()
            speech_streams.clear()

        def on_streaming_transcript(update: StreamingTranscriptUpdate) -> None:
            if debug and update.phase is not TranscriptPhase.FINAL:
                stable = f"; stable={update.stable_text}" if update.stable_text else ""
                print(
                    f"[{update.phase.value}][{update.label}] "
                    f"{update.transcript.text}{stable}"
                )

        try:
            AudioVisualSessionRunner(
                presence,
                voice,
                segmenter,
                overlap_detector,
                separator=separator,
                transcriber=transcriber,
                camera_index=args.camera,
                microphone_device=device,
                on_transcript=None,
                on_streaming_transcript=on_streaming_transcript,
                on_turn=on_turn if needs_transcription else None,
                on_user_speech_start=on_user_speech_start,
                assistant_speaking=(
                    (lambda: speech_output.echo_suppression_active)
                    if speech_output is not None
                    else None
                ),
                assistant_visual_active=(
                    (lambda: speech_output.state is SpeechOutputState.PLAYING)
                    if speech_output is not None
                    else None
                ),
                assistant_audio_level=assistant_audio_meter.level,
                echo_canceller=echo_canceller,
                auto_voice_enrollment=True,
                show_transcript_overlay=not debug,
                enable_streaming_preview=not args.no_streaming_preview,
            ).run()
        except KeyboardInterrupt:
            print("\nStopped audio-visual session.")
        finally:
            if chat_runner is not None:
                chat_runner.close(wait=False)
            if speech_output is not None:
                speech_output.close(wait=True)
            if echo_canceller is not None:
                echo_canceller.close()
        return 0

    if args.command == "voices":
        if args.voice_command == "list":
            identities = [
                {
                    "person_id": person.id,
                    "name": person.name,
                    "voice_consented": container.voices.has_consent(person.id),
                    "voice_templates": container.voices.sample_count(person.id),
                }
                for person in container.faces.list_people()
            ]
            print(json.dumps(identities, ensure_ascii=False, indent=2))
            return 0
        if args.voice_command == "setup-separation-model":
            if not args.accept_model_license:
                raise SystemExit(
                    "SpeechBrain sepformer-wham is Apache-2.0 licensed; review "
                    "https://huggingface.co/speechbrain/sepformer-wham and rerun "
                    "with --accept-model-license"
                )
            installed = install_sepformer_model(
                settings.voice_separation_model_dir,
                accept_model_license=True,
            )
            print(f"Installed {installed}")
            return 0
        if args.voice_command == "revoke":
            if not container.voices.revoke_consent(args.person_id):
                raise SystemExit(f"voice enrollment not found: {args.person_id}")
            return 0
        microphone_allowed = args.allow_microphone_processing or _confirm(
            "Allow Kinveil to use the microphone and analyze speech locally in memory? "
            "Raw audio is not recorded"
        )
        if not microphone_allowed:
            raise SystemExit("microphone access and transient voice processing were not granted")
        enrollment_person = None
        if args.person_id:
            try:
                enrollment_person = container.faces.get_person(args.person_id)
            except KeyError as exc:
                raise SystemExit(str(exc)) from exc
        embedding_model = args.embedding_model or settings.voice_embedding_model
        vad_model = args.vad_model or settings.voice_vad_model
        if not embedding_model.is_file() or not vad_model.is_file():
            raise SystemExit(
                "voice models are missing; run: kinveil voices setup-models --accept-model-licenses"
            )
        backend = SherpaOnnxVoiceBackend(embedding_model)
        engine = VoiceIdentityEngine(backend, container.voices)
        segmenter = AdaptivePauseSegmenter(SherpaVadSegmenter(vad_model))
        prompted_tracks: set[str] = set()

        def report(snapshot: SpeakerTrackSnapshot, duration: float) -> None:
            confidence = (
                f" match={snapshot.identity_confidence:.2f}"
                if snapshot.persistent
                else " temporary"
            )
            print(
                f"{snapshot.label}: {duration:.1f}s; "
                f"observations={snapshot.observations};{confidence}"
            )
            if (
                enrollment_person is None
                or snapshot.persistent
                or snapshot.observations < 3
                or snapshot.track_id in prompted_tracks
            ):
                return
            prompted_tracks.add(snapshot.track_id)
            if _confirm(
                f"Does {enrollment_person.name} consent to Kinveil storing voice "
                "templates on this device for future recognition?"
            ):
                saved = engine.persist_track(
                    snapshot.track_id,
                    enrollment_person.id,
                    voice_consent=True,
                )
                print(f"Saved voice identity for {saved.label}.")
            else:
                print(f"{snapshot.label} remains temporary for this session.")

        device = int(args.device) if args.device and args.device.isdigit() else args.device
        try:
            MicrophoneVoiceRunner(
                engine,
                segmenter,
                device=device,
                on_result=report,
            ).run()
        except KeyboardInterrupt:
            print("\nStopped listening.")
        return 0

    if args.face_command == "list":
        people = [
            _person_json(person, container.faces.pose_counts(person.id))
            for person in container.faces.list_people()
        ]
        print(json.dumps(people, ensure_ascii=False, indent=2))
        return 0
    if args.face_command == "delete":
        if not container.faces.delete_person(args.person_id):
            raise SystemExit(f"person not found: {args.person_id}")
        return 0
    if args.face_command == "name":
        if not args.confirmed:
            raise SystemExit("refusing to save an unconfirmed conversational name")
        person = container.faces.set_display_name(args.person_id, args.display_name)
        print(
            json.dumps(
                _person_json(person, container.faces.pose_counts(person.id)),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.face_command == "revoke-biometrics":
        if not container.faces.revoke_biometric_consent(args.person_id):
            raise SystemExit(f"person not found: {args.person_id}")
        return 0

    if args.face_command == "watch":
        preapproved = args.allow_camera_processing or (
            args.allow_camera and args.allow_transient_processing
        )
        camera_processing_allowed = preapproved or _confirm(
            "Allow Kinveil to open the camera and keep the 10 most recent unknown face "
            "embeddings locally for return recognition? Frames are not recorded"
        )
        if not camera_processing_allowed:
            raise SystemExit("camera access and transient face processing were not granted")
        backend = InsightFaceBackend(settings.face_model, settings.detector_size)
        engine = PresenceEngine(
            backend,
            container.faces,
            PresencePermissions(
                camera_allowed=True,
                transient_processing_allowed=True,
            ),
            identity_threshold=settings.face_threshold,
            identity_margin=settings.face_margin,
        )
        CameraPresenceRunner(
            engine,
            camera_index=args.camera,
            sample_interval_seconds=args.interval,
        ).run()
        return 0
    backend = InsightFaceBackend(settings.face_model, settings.detector_size)
    if args.face_command == "enroll-video":
        result = FaceEnrollment(backend, container.faces).enroll_video(
            args.name, args.video, consent=args.consent
        )
        print(
            json.dumps(
                {
                    "person": _person_json(
                        result.person, container.faces.pose_counts(result.person.id)
                    ),
                    "frames_seen": result.frames_seen,
                    "samples_saved": result.samples_saved,
                    "rejected_frames": result.rejected_frames,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    recognizer = FaceRecognizer(container.faces, settings.face_threshold, settings.face_margin)
    matches = recognize_image(args.image, backend, recognizer)
    print(json.dumps([match.__dict__ for match in matches], ensure_ascii=False, indent=2))
    return 0


def _print_debug_transcript(result: ActiveSpeakerResult, transcript: Transcript) -> None:
    metrics = []
    if transcript.audio_duration is not None:
        metrics.append(f"audio={transcript.audio_duration:.2f}s")
    if transcript.audio_rms is not None:
        metrics.append(f"rms={transcript.audio_rms:.4f}")
    if transcript.language:
        metrics.append(f"lang={transcript.language}")
    metrics.append(f"lip={result.lip_score:.3f}")
    detail = f"{'; '.join(metrics)}; {result.reason}"
    print(f"[{result.label}] {transcript.text} ({detail})")


def _print_debug_turn(turn: UserTurn) -> None:
    metrics = [f"segments={turn.segment_count}"]
    if turn.audio_duration:
        metrics.append(f"audio={turn.audio_duration:.2f}s")
    if turn.audio_rms is not None:
        metrics.append(f"rms={turn.audio_rms:.4f}")
    if turn.language:
        metrics.append(f"lang={turn.language}")
    metrics.append(f"identity={turn.identity_status}")
    metrics.append(f"lip={turn.lip_score:.3f}")
    print(f"[final][{turn.label}] {turn.text} ({'; '.join(metrics)})")


def _create_session_transcriber(
    args: argparse.Namespace, settings: Settings
) -> AudioTranscriber | None:
    if args.whisper_model_dir is not None:
        return SherpaOnnxWhisperTranscriber(
            args.whisper_model_dir, language=args.transcription_language
        )
    if args.zipformer_model_dir is not None:
        return SherpaOnnxZipformerTranscriber(args.zipformer_model_dir)
    if args.paraformer_model_dir is not None:
        if not args.paraformer_model_dir.is_dir():
            raise SystemExit(f"Paraformer model directory not found: {args.paraformer_model_dir}")
        return SherpaOnnxParaformerTranscriber(args.paraformer_model_dir)
    if args.command != "start" and args.asr_language is None:
        return None
    try:
        if args.asr_language == "zh":
            return SherpaOnnxParaformerTranscriber(settings.voice_paraformer_model_dir)
        return SherpaOnnxWhisperTranscriber(
            settings.voice_transcription_model_dir, language="en", overlap_seconds=0.0
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            f"{exc}\nInstall both ASR models with: "
            "kinveil voices setup-asr-models --accept-model-licenses"
        ) from None


def _resolve_tts_model_directory(args: argparse.Namespace, default: Path) -> Path:
    directory = args.tts_model_dir or default
    if not directory.is_dir():
        raise SystemExit(
            "Kokoro TTS model is missing; run: kinveil tts setup-model "
            "--accept-model-license or pass --tts-model-dir"
        )
    return directory


def _build_speech_output(
    args: argparse.Namespace,
    model_directory: Path,
    *,
    on_render_audio: Callable[[np.ndarray, int], None] | None = None,
) -> SpeechOutputManager:
    device = args.output_device
    if device and device.isdigit():
        device = int(device)
    return SpeechOutputManager(
        SherpaOnnxKokoroTTS(
            model_directory,
            default_voice_id=args.tts_voice_id,
            speed=args.tts_speed,
        ),
        SoundDeviceAudioPlayer(device=device, on_render_audio=on_render_audio),
        on_error=lambda exc: print(f"[tts error] {exc}"),
    )


def _run_text_debug(session: ChatSession, speech_output: SpeechOutputManager) -> int:
    print("Text input mode. Replies are spoken in English. /quit, Ctrl+D or Ctrl+C to exit.")
    try:
        while True:
            text = input("You > ").strip()
            if text == "/quit":
                break
            if not text:
                continue
            now = monotonic()
            turn = UserTurn(
                person_id=None,
                label="Console",
                text=text,
                started_at=now,
                ended_at=now,
                identity_status="transient",
                segment_count=0,
                language=None,
                audio_duration=0.0,
                audio_rms=None,
                lip_score=0.0,
                attribution_reasons=(),
                subject_ref="debug-console",
            )
            stream = speech_output.open_stream()
            try:
                response = session.respond(turn, on_delta=stream.feed)
            except (ChatConnectionError, ContextOverflowError) as exc:
                speech_output.interrupt()
                print(f"[chat error] {exc}")
                continue
            stream.close()
            _print_chat_response(turn, response)
            speech_output.wait_until_idle()
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


def _print_chat_response(turn: UserTurn, text: str) -> None:
    if text:
        print(f"[Kinveil → {turn.label}] {text}")


def _handle_chat_response(
    turn: UserTurn,
    text: str,
    speech_output: SpeechOutputManager | None,
) -> None:
    _print_chat_response(turn, text)
    if text and not text.startswith("[chat error]") and speech_output is not None:
        speech_output.speak(text, replace=False)


def _person_json(person: Person, pose_counts: dict[str, int] | None = None) -> dict[str, object]:
    return {
        "id": person.id,
        "display_name": person.display_name,
        "local_alias": person.local_alias,
        "label": person.name,
        "created_at": person.created_at.isoformat(),
        "sample_count": person.sample_count,
        "pose_counts": pose_counts or {},
        "biometric_consented_at": (
            person.biometric_consented_at.isoformat() if person.biometric_consented_at else None
        ),
    }


def _confirm(prompt: str) -> bool:
    try:
        answer = input(f"{prompt} [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


if __name__ == "__main__":
    raise SystemExit(main())
