import hashlib
import io
import sys
import tarfile
import threading
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from kinveil import cli
from kinveil.audio import SpeechOutputManager, SpeechOutputState, SynthesizedSpeech
from kinveil.audio import tts as tts_module
from kinveil.audio.tts import (
    _decode_pcm_wav,
    _encode_pcm16_wav,
    _parse_voice_id,
    normalize_for_speech,
    split_for_speech,
)
from kinveil.cli import build_parser


def test_generated_samples_are_encoded_as_mono_pcm16_wav():
    data = _encode_pcm16_wav(np.array([-1.0, 0.0, 1.0], dtype=np.float32), 24_000)

    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 24_000
        assert wav.getnframes() == 3

    samples, sample_rate = _decode_pcm_wav(data)
    assert sample_rate == 24_000
    assert np.allclose(samples, [-32767 / 32768, 0.0, 32767 / 32768])


def test_sounddevice_player_retries_and_feeds_aec_the_device_rate(monkeypatch):
    written = []
    references = []
    settings = []
    closed = []

    class PortAudioError(Exception):
        pass

    class OutputStream:
        def __init__(self, **kwargs):
            self.attempt = len(settings)
            settings.append(kwargs)

        def start(self):
            if self.attempt == 0:
                raise PortAudioError("device briefly unavailable")

        def stop(self, *, ignore_errors):
            assert not ignore_errors

        def close(self):
            closed.append(self.attempt)

        def write(self, block):
            written.append(block.copy())

    def query_devices(device, *, kind):
        assert (device, kind) == (None, "output")
        return {
            "name": "Headphones",
            "index": 2,
            "max_output_channels": 2,
            "default_samplerate": 44_100.0,
        }

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            OutputStream=OutputStream, query_devices=query_devices, PortAudioError=PortAudioError
        ),
    )
    samples = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
    speech = SynthesizedSpeech(_encode_pcm16_wav(samples, 24_000), "audio/wav", 24_000)
    player = tts_module.SoundDeviceAudioPlayer(
        block_seconds=0.01,
        on_render_audio=lambda block, rate: references.append((block.copy(), rate)),
    )

    assert player.play(speech, threading.Event())
    assert settings == [dict(channels=2, dtype="float32", samplerate=44_100, device=2)] * 2
    assert closed == [0, 1]
    assert [rate for _, rate in references] == [44_100, 44_100]
    playback = np.concatenate(written)
    assert playback.shape == (882, 2)
    assert np.allclose(
        np.concatenate([block for block, _ in references]),
        playback[:, 0],
    )
    assert np.array_equal(playback[:, 0], playback[:, 1])


def test_kokoro_voice_id_must_be_numeric():
    assert _parse_voice_id("48") == 48
    with pytest.raises(ValueError, match="numeric"):
        _parse_voice_id("xiaoyi")


def test_tts_synthesize_command_exposes_model_voice_and_speed():
    args = build_parser().parse_args(
        [
            "tts",
            "synthesize",
            "你好 Kinveil",
            "--output",
            "reply.wav",
            "--voice-id",
            "7",
            "--speed",
            "1.1",
        ]
    )

    assert args.command == "tts"
    assert args.tts_command == "synthesize"
    assert args.voice_id == 7
    assert args.speed == 1.1

    defaults = build_parser().parse_args(
        ["tts", "synthesize", "你好", "--output", "reply.wav"]
    )
    assert defaults.voice_id == 3


def test_tts_model_setup_requires_explicit_license_acceptance():
    args = build_parser().parse_args(["tts", "setup-model"])

    assert args.tts_command == "setup-model"
    assert not args.accept_model_license


def test_kokoro_installer_hash_checks_and_extracts_archive(monkeypatch, tmp_path):
    archive = io.BytesIO()
    root = "kokoro-multi-lang-v1_0"
    files = {
        f"{root}/model.onnx": b"model",
        f"{root}/voices.bin": b"voices",
        f"{root}/tokens.txt": b"tokens",
        f"{root}/espeak-ng-data/data": b"data",
        f"{root}/lexicon-us-en.txt": b"lexicon",
    }
    with tarfile.open(fileobj=archive, mode="w:bz2") as bundle:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    payload = archive.getvalue()
    monkeypatch.setattr(
        tts_module,
        "KOKORO_ARCHIVE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )
    destination = tmp_path / root

    installed = tts_module.install_kokoro_model(
        destination,
        accept_model_license=True,
        downloader=lambda _url, path: path.write_bytes(payload),
    )

    assert installed == destination
    assert (installed / "model.onnx").read_bytes() == b"model"
    assert (installed / "espeak-ng-data" / "data").read_bytes() == b"data"


def test_kokoro_installer_rejects_unsafe_archive(monkeypatch, tmp_path):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:bz2") as bundle:
        member = tarfile.TarInfo("../outside")
        member.size = 3
        bundle.addfile(member, io.BytesIO(b"bad"))
    payload = archive.getvalue()
    monkeypatch.setattr(
        tts_module,
        "KOKORO_ARCHIVE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )

    with pytest.raises(ValueError, match="unsafe archive path"):
        tts_module.install_kokoro_model(
            tmp_path / "kokoro",
            accept_model_license=True,
            downloader=lambda _url, path: path.write_bytes(payload),
        )


def test_start_exposes_tts_playback_options():
    args = build_parser().parse_args(
        [
            "start",
            "--tts-model-dir",
            "kokoro",
            "--tts-voice-id",
            "7",
            "--tts-speed",
            "1.15",
            "--output-device",
            "3",
        ]
    )

    assert args.tts_model_dir.name == "kokoro"
    assert args.tts_voice_id == 7
    assert args.tts_speed == 1.15
    assert args.output_device == "3"
    assert not args.no_tts

    text_only = build_parser().parse_args(["start", "--no-tts"])
    assert text_only.no_tts
    assert text_only.tts_voice_id == 3


def test_start_rejects_a_non_english_tts_voice():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["start", "--tts-voice-id", "48"])
    assert error.value.code == 2


def test_text_is_split_into_speakable_sentences_and_bounded_chunks():
    assert split_for_speech("你好。How are you? 我很好！") == (
        "你好。",
        "How are you?",
        "我很好！",
    )
    chunks = split_for_speech(
        "这是一个很长的句子，没有句号但是需要安全切开",
        maximum_characters=8,
    )
    assert all(0 < len(chunk) <= 8 for chunk in chunks)


def test_markdown_is_normalized_before_speech():
    text = (
        "# 结果\n- **状态**：[连接成功](https://example.com)"
        "\n```python\nprint('skip')\n```"
    )

    assert normalize_for_speech(text) == "结果\n状态：连接成功"


class _RecordingTTS:
    def __init__(self):
        self.texts = []

    def synthesize(self, text, voice=None):
        del voice
        self.texts.append(text)
        return SynthesizedSpeech(text.encode(), "audio/wav", 24_000)


class _RecordingPlayer:
    def __init__(self):
        self.items = []

    def play(self, speech, stop):
        if not stop.is_set():
            self.items.append(speech.audio.decode())
        return not stop.is_set()


def _wait_for(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached")


def test_debug_text_input_streams_replies_into_playback_without_sensing(
    monkeypatch, tmp_path, capsys
):
    tts = _RecordingTTS()
    player = _RecordingPlayer()
    spoken = ["It costs 2.5 dollars.", "I can say more 🙂", "I remember."]
    requests = []

    class ChatEndpoint:
        def stream(self, request):
            assert "Reply in English regardless of the input language" in request.messages[0].content
            requests.append(request)
            if len(requests) == 1:
                yield "It costs 2."
                assert not player.items
                yield "5 dollars. "
                _wait_for(lambda: player.items == spoken[:1])
                yield "I can say more \ud83d"
                yield "\ude42"
            else:
                yield spoken[2]

    def typed_input(_prompt):
        if not requests:
            return "请说两句"
        if len(requests) == 1:
            assert player.items == spoken[:2]
            return "刚才我说什么\udce2\udc80？"
        assert player.items == spoken
        raise EOFError

    def tts_for_test(directory, *, default_voice_id, speed):
        assert directory == tmp_path
        assert (default_voice_id, speed) == (3, 1.0)
        return tts

    def reject_sensing(*_args, **_kwargs):
        pytest.fail("text input should not initialize face, audio input, or ASR")

    monkeypatch.setattr("builtins.input", typed_input)
    monkeypatch.setattr(
        cli, "prepare_session_chat", lambda _: SimpleNamespace(config=None, api_key="fixture")
    )
    monkeypatch.setattr(cli, "OpenAICompatibleLanguageModel", lambda *_: ChatEndpoint())
    monkeypatch.setattr(cli, "SherpaOnnxKokoroTTS", tts_for_test)
    monkeypatch.setattr(cli, "SoundDeviceAudioPlayer", lambda **_: player)
    monkeypatch.setattr(cli, "InsightFaceBackend", reject_sensing)
    monkeypatch.setattr(cli, "AudioVisualSessionRunner", reject_sensing)
    monkeypatch.setattr(cli, "_confirm", reject_sensing)

    assert cli.main([
        "--data-dir", str(tmp_path),
        "start", "--debug", "--text-input", "--tts-model-dir", str(tmp_path),
    ]) == 0
    assert [message.content for message in requests[1].messages if message.role != "system"] == [
        "请说两句", "It costs 2.5 dollars. I can say more 🙂", "刚才我说什么\ufffd\ufffd？",
    ]
    assert not requests[1].tools
    assert tts.texts == spoken
    assert "[Kinveil → Console] It costs 2.5 dollars. I can say more" in capsys.readouterr().out


def test_english_speech_splits_sentences_without_breaking_titles_and_decimals():
    assert split_for_speech("Ask Dr. Lee. It costs 2.5 dollars. Thanks.") == (
        "Ask Dr. Lee.",
        "It costs 2.5 dollars.",
        "Thanks.",
    )


def test_speech_output_synthesizes_and_plays_sentences_in_order():
    tts = _RecordingTTS()
    player = _RecordingPlayer()
    output = SpeechOutputManager(tts, player)

    output.speak("第一句。第二句！")
    _wait_for(lambda: output.state is SpeechOutputState.IDLE and len(player.items) == 2)
    output.close()

    assert tts.texts == ["第一句。", "第二句！"]
    assert player.items == tts.texts


def test_speech_output_reports_device_failure_once_and_retries_the_next_reply():
    errors = []

    class RecoveringPlayer(_RecordingPlayer):
        def play(self, speech, stop):
            if not errors:
                raise tts_module.AudioPlaybackError("Headphones unavailable")
            return super().play(speech, stop)

    player = RecoveringPlayer()
    with SpeechOutputManager(_RecordingTTS(), player, on_error=errors.append) as output:
        output.speak("First sentence. Second sentence.")
        output.wait_until_idle()
        assert [str(error) for error in errors] == ["Headphones unavailable"]
        assert not player.items

        output.speak("The headphones are back.")
        output.wait_until_idle()
        assert player.items == ["The headphones are back."]


def test_speech_output_prepares_the_second_sentence_while_the_first_plays():
    first_playing = threading.Event()
    second_synthesized = threading.Event()
    release_first = threading.Event()

    class OverlapTTS(_RecordingTTS):
        def synthesize(self, text, voice=None):
            speech = super().synthesize(text, voice)
            if text == "Second sentence." and first_playing.wait(1.0):
                second_synthesized.set()
            return speech

    class OverlapPlayer(_RecordingPlayer):
        def play(self, speech, stop):
            if speech.audio.decode() == "First sentence.":
                first_playing.set()
                release_first.wait(2.0)
            return super().play(speech, stop)

    player = OverlapPlayer()
    with SpeechOutputManager(OverlapTTS(), player) as output:
        output.speak("First sentence. Second sentence.")
        try:
            assert second_synthesized.wait(1.0)
            assert output.state is SpeechOutputState.PLAYING
            assert player.items == []
        finally:
            release_first.set()
        output.wait_until_idle()
        assert player.items == ["First sentence.", "Second sentence."]


def test_speech_output_keeps_echo_guard_after_playback_and_matches_spoken_text():
    player = _RecordingPlayer()
    output = SpeechOutputManager(_RecordingTTS(), player)

    output.speak("我是 Kinveil，一个运行在你设备上的私人 AI 助手。")
    _wait_for(lambda: output.state is SpeechOutputState.IDLE and bool(player.items))

    assert output.echo_suppression_active
    assert output.is_likely_echo("我是Kinveil，一个私人AI助手")
    assert not output.is_likely_echo("请帮我看看今天的日程")
    output.close()


def test_streaming_speech_plays_complete_sentence_before_response_finishes():
    player = _RecordingPlayer()
    output = SpeechOutputManager(_RecordingTTS(), player)
    stream = output.open_stream()

    stream.feed("第一句。第二")
    _wait_for(lambda: player.items == ["第一句。"])

    assert output.echo_suppression_active
    stream.feed("句！")
    stream.close()
    _wait_for(lambda: player.items == ["第一句。", "第二句！"])
    output.close()


def test_serial_chat_replies_play_in_order_even_when_the_second_arrives_early():
    started = threading.Event()
    release = threading.Event()

    class SlowFirstReply(_RecordingPlayer):
        def play(self, speech, stop):
            if speech.audio.decode() == "First reply.":
                started.set()
                assert release.wait(2.0)
            return super().play(speech, stop)

    player = SlowFirstReply()
    with SpeechOutputManager(_RecordingTTS(), player) as output:
        stream = output.open_stream(replace=False)
        stream.feed("First reply. ")
        stream.close()
        try:
            assert started.wait(1.0)
            cli._handle_chat_response(SimpleNamespace(label="Alice"), "Second reply.", output)
        finally:
            release.set()
        output.wait_until_idle()

    assert player.items == ["First reply.", "Second reply."]


def test_speech_output_interrupt_stops_active_and_queued_playback():
    started = threading.Event()
    stopped = threading.Event()

    class BlockingPlayer(_RecordingPlayer):
        def play(self, speech, stop):
            if speech.audio.decode() != "这是一段回复。":
                return super().play(speech, stop)
            started.set()
            assert stop.wait(1.0)
            stopped.set()
            return False

    player = BlockingPlayer()
    with SpeechOutputManager(_RecordingTTS(), player) as output:
        output.speak("这是一段回复。", replace=False)
        assert started.wait(1.0)
        output.speak("排队中的回复。", replace=False)

        assert output.interrupt()
        assert stopped.wait(1.0)
        output.speak("新的话轮。", replace=False)
        output.wait_until_idle()

    assert player.items == ["新的话轮。"]


def test_new_reply_supersedes_one_still_being_synthesized():
    synthesis_started = threading.Event()
    release = threading.Event()

    class BlockingTTS(_RecordingTTS):
        def synthesize(self, text, voice=None):
            speech = super().synthesize(text, voice)
            if text == "旧回复。":
                synthesis_started.set()
                assert release.wait(1.0)
            return speech

    tts = BlockingTTS()
    player = _RecordingPlayer()
    output = SpeechOutputManager(tts, player)
    output.speak("旧回复。")
    assert synthesis_started.wait(1.0)
    assert not output.echo_suppression_active
    output.speak("新回复。")
    release.set()
    _wait_for(lambda: player.items == ["新回复。"])
    output.close()
