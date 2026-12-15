"""Unit tests for main.py's integration logic that do NOT require a GPU or
Ollama: CLI parsing, wav chunking (downmix/resample), the UI fan-out
thread, the wav feeder thread, Pipeline shutdown idempotency, and the
LiveOverlay progressive-partial-line subclass (via pytest-qt, no real
overlay.py changes -- see main.py's module docstring).

GPU-requiring pipeline behavior (the real Kyutai model + live Ollama) is
covered by tests/test_e2e.py (@pytest.mark.gpu).
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import main
from livecap.config import OverlayConfig
from livecap.contract import TranscriptSegment, TranslatedSegment, make_ui_queue
from livecap.translog import TranscriptLogger
from tests.test_translator import ollama_mock as ollama_mock

# --- CLI argument parsing ----------------------------------------------------


def test_parse_args_defaults() -> None:
    args = main.parse_args([])
    assert args.config == main.DEFAULT_CONFIG_PATH
    assert args.input_wav is None
    assert args.no_overlay is False
    assert args.device == "cuda"
    assert args.log_level == "INFO"


def test_parse_args_input_wav_and_no_overlay() -> None:
    args = main.parse_args(
        [
            "--config",
            "custom.yaml",
            "--input-wav",
            "foo.wav",
            "--no-overlay",
            "--device",
            "cpu",
        ]
    )
    assert args.config == "custom.yaml"
    assert args.input_wav == "foo.wav"
    assert args.no_overlay is True
    assert args.device == "cpu"


def test_parse_args_rejects_invalid_log_level() -> None:
    with pytest.raises(SystemExit):
        main.parse_args(["--log-level", "VERBOSE"])


# --- chunk_wav_file: pure signal-processing path, no GPU --------------------


def test_chunk_wav_file_slices_into_80ms_blocks_from_real_fixture() -> None:
    fixture = Path(__file__).parent / "fixtures" / "test_fr.wav"
    chunks = main.chunk_wav_file(fixture)

    assert len(chunks) > 1
    expected_frame_size = int(main.TARGET_RATE * main.BLOCK_MS / 1000)
    for chunk in chunks[:-1]:
        assert chunk.samples.shape == (expected_frame_size,)
        assert chunk.samples.dtype == np.float32
    assert chunks[-1].samples.size <= expected_frame_size
    # timestamps strictly increase (monotonic replay clock)
    for a, b in zip(chunks, chunks[1:]):
        assert b.timestamp >= a.timestamp


def test_chunk_wav_file_downmixes_and_resamples_non_native_wav(tmp_path: Path) -> None:
    """A stereo 8 kHz wav (neither the capture pipeline's native rate nor
    channel count) must come out mono at 16 kHz, matching AudioChunk's
    contract (livecap/contract.py)."""
    duration_s = 0.5
    src_rate = 8_000
    n = int(duration_s * src_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 220 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    wav_path = tmp_path / "stereo_8k.wav"
    sf.write(str(wav_path), stereo, src_rate)

    chunks = main.chunk_wav_file(wav_path)

    assert all(chunk.samples.ndim == 1 for chunk in chunks)
    total_samples = sum(chunk.samples.size for chunk in chunks)
    expected = round(n * main.TARGET_RATE / src_rate)
    # resample_mono_to_16k (livecap/capture.py) rounds to the nearest sample count.
    assert abs(total_samples - expected) <= 1


# --- PipelineMetrics ---------------------------------------------------------


def test_pipeline_metrics_latency_none_until_both_timestamps_set() -> None:
    metrics = main.PipelineMetrics()
    assert metrics.first_segment_to_translation_ms is None

    metrics.first_final_segment_at = 10.0
    assert metrics.first_segment_to_translation_ms is None

    metrics.first_translation_at = 10.25
    assert metrics.first_segment_to_translation_ms == pytest.approx(250.0)


@pytest.fixture
def wav_session(monkeypatch, ollama_mock, tmp_path):
    """Run the pipeline with scripted ASR tokens and the existing HTTP fixture."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(
        main, "TranslatorThread",
        partial(main.TranslatorThread, chat_url=ollama_mock.chat_url,
                tags_url=ollama_mock.tags_url, poll_timeout=0.02),
    )
    path = Path(__file__).resolve().parent / "fixtures" / "test_en.wav"

    class ScriptedAsr:
        tokens = []
        delay = 0.0
        starts = []

        def __init__(self, device):
            self.starts.append(device)

        def push_chunk(self, chunk):
            return [main.AsrToken("", True, chunk.timestamp)]

        def flush(self):
            time.sleep(self.delay)
            return [main.AsrToken(text, False, time.monotonic()) for text in self.tokens]

    monkeypatch.setattr(main, "KyutaiStreamingAsr", ScriptedAsr)
    return replace(_config_for_panel(), log_transcript=True), path, ScriptedAsr


def test_wav_waits_for_slow_final_flush_and_transcript(wav_session, monkeypatch):
    config, path, asr = wav_session
    monkeypatch.setattr(main, "STAGE_JOIN_TIMEOUT_S", 0.02)
    asr.delay = 0.3
    asr.tokens = ["Hello everyone"]
    result = main.run_input_wav_pipeline(config, path)
    assert [s.source.text for s in result.translated_segments] == ["Hello everyone"]
    assert "mock translation" in result.transcript_path.read_text(encoding="utf-8")


def test_live_overlay_appears_only_after_microphone_opens(wav_session, qapp, monkeypatch):
    from PyQt6.QtCore import QTimer
    from tests.test_capture import FakePyAudio, FakePyAudioModule, LOOPBACK_DEVICE, MIC_DEVICE

    config, _, _ = wav_session
    pa = FakePyAudio(loopback_device=LOOPBACK_DEVICE, mic_device=MIC_DEVICE)
    monkeypatch.setattr(
        main, "AudioCapture", partial(main.AudioCapture, pyaudio_module=FakePyAudioModule(pa))
    )
    streams_at_show = []

    class ObservedOverlay(main._build_live_overlay_class()):
        def show(self):
            streams_at_show.append(len(pa.streams))
            super().show()
            QTimer.singleShot(0, self.request_close)

    monkeypatch.setattr(main, "_build_live_overlay_class", lambda: ObservedOverlay)
    timer = QTimer()
    timer.timeout.connect(qapp.quit)
    timer.start(5000)
    try:
        assert main.run_with_overlay(config, input_wav=None, device="cpu") == 0
    finally:
        timer.stop()
    assert streams_at_show == [2]


@pytest.mark.parametrize("paused", [False, True])
def test_wav_overlay_stays_open_after_workers_finish(wav_session, qapp, monkeypatch, paused):
    from PyQt6.QtCore import QTimer
    from livecap.overlay import Overlay

    config, path, asr = wav_session
    asr.tokens = ["Hello everyone."]
    if paused:
        config = replace(config, overlay=replace(config.overlay, history=400))
        asr.tokens.extend(f"Hello {i}." for i in range(1, 40))

        class PausedOverlay(main._build_live_overlay_class()):
            def show(self):
                self.toggle_pause()
                super().show()

        monkeypatch.setattr(main, "_build_live_overlay_class", lambda: PausedOverlay)
    visible_text = []
    finished_at = None
    timer = QTimer()
    deadline = time.monotonic() + 5

    def close_after_reading():
        nonlocal finished_at
        if time.monotonic() >= deadline:
            qapp.quit()
            return
        if not asr.starts:
            return
        for worker in threading.enumerate():
            if isinstance(worker, main.PipelineThread):
                return
        if finished_at is None:
            finished_at = time.monotonic()
        if time.monotonic() - finished_at < 0.3:
            return
        for window in qapp.topLevelWidgets():
            if isinstance(window, Overlay) and window.isVisible():
                if window._paused:
                    window.toggle_pause()
                    window._poll_ui_queue()
                    window._poll_partial_queue()
                visible_text.extend(line.text for line in window._render_lines)
                window.request_close()
                return

    timer.timeout.connect(close_after_reading)
    timer.start(100)
    try:
        code = main.run_with_overlay(
            replace(config, log_transcript=False), input_wav=str(path), device="cpu"
        )
    finally:
        timer.stop()
    assert code == 0
    assert "Hello everyone." in visible_text
    assert "mock translation" in visible_text
    if paused:
        assert visible_text[::2] == asr.tokens
        assert visible_text[1::2] == ["mock translation"] * 40


def test_wav_translates_the_entire_backlog(wav_session, ollama_mock):
    config, path, asr = wav_session
    asr.tokens = [f"Hello {i}." for i in range(40)]
    ollama_mock.chat_delay_s = 0.015
    result = main.run_input_wav_pipeline(config, path)
    assert [s.source.text for s in result.translated_segments] == asr.tokens
    assert [s.text for s in result.translated_segments] == ["mock translation"] * 40
    assert result.metrics.segments_seen == result.metrics.translations_seen == 40
    assert result.metrics.originals_seen == 0


def _run_wav(path):
    config = Path(main.__file__).parent / "config.yaml"
    return main.run(["--config", str(config), "--input-wav", str(path), "--no-overlay"])


@pytest.mark.parametrize("exists", [False, True])
def test_invalid_wav_fails_before_model_start(wav_session, tmp_path, exists, caplog):
    _, _, asr = wav_session
    path = tmp_path / "broken.wav"
    if exists:
        path.write_bytes(b"invalid")
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert not asr.starts


def test_truncated_wav_without_frames_is_rejected_before_start(wav_session, tmp_path, caplog):
    _, _, asr = wav_session
    path = tmp_path / "tronque.wav"
    path.write_bytes(bytes.fromhex(
        "524946462600000057415645666d74201000000001000100803e0000"
        "007d0000020010006461746102000000"
    ))
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert not asr.starts


@pytest.mark.parametrize("adjust_container", [False, True])
def test_truncated_wav_with_one_frame_is_rejected_before_start(
    wav_session, tmp_path, caplog, ollama_mock, adjust_container
):
    _, fixture, asr = wav_session
    path = tmp_path / "tronque.wav"
    data = bytearray(fixture.read_bytes()[:48])
    if adjust_container:
        data[4:8] = (len(data) - 8).to_bytes(4, "little")
    path.write_bytes(data)
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert not asr.starts
    assert not ollama_mock.load_requests


def test_truncated_rf64_is_rejected_before_start(wav_session, tmp_path, caplog, ollama_mock):
    _, fixture, asr = wav_session
    path = tmp_path / "incomplete.wav"
    samples, rate = sf.read(str(fixture), dtype="int16")
    sf.write(str(path), samples, rate, format="RF64", subtype="PCM_16")
    main._check_wav_extent(path)
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size // 2)
    assert 0 < sf.info(str(path)).frames < len(samples)
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert not asr.starts
    assert not ollama_mock.load_requests


def test_truncated_wave64_is_rejected_before_start(wav_session, tmp_path, caplog, ollama_mock):
    _, fixture, asr = wav_session
    path = tmp_path / "incomplete.w64"
    samples, rate = sf.read(str(fixture), dtype="int16")
    sf.write(str(path), samples, rate, format="W64", subtype="PCM_16")
    main._check_wav_extent(path)
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size // 2)
    assert 0 < sf.info(str(path)).frames < len(samples)
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert not asr.starts
    assert not ollama_mock.load_requests


def test_espeak_stdout_wav_preserves_all_samples(wav_session, tmp_path):
    _, fixture, asr = wav_session
    path = tmp_path / "voice.wav"
    samples, rate = sf.read(str(fixture), dtype="int16")
    sf.write(str(path), samples, rate, subtype="PCM_16")
    data = bytearray(path.read_bytes())
    assert data[36:40] == b"data"
    data[4:8] = bytes.fromhex("24 f0 ff 7f")
    data[40:44] = bytes.fromhex("00 f0 ff 7f")
    path.write_bytes(data)
    assert _run_wav(path) == 0
    assert asr.starts
    decoded = np.concatenate([chunk.samples for chunk in main.chunk_wav_file(path)])
    original, _ = sf.read(str(fixture), dtype="float32")
    np.testing.assert_array_equal(decoded, original)


def test_wav_with_unknown_pipe_sizes_preserves_all_samples(wav_session, tmp_path):
    _, fixture, asr = wav_session
    path = tmp_path / "capture.wav"
    data = bytearray(fixture.read_bytes())
    audio_size = data.index(b"data") + 4
    data[4:8] = data[audio_size:audio_size + 4] = b"\xff" * 4
    path.write_bytes(data)
    assert _run_wav(path) == 0
    assert asr.starts
    decoded = np.concatenate([chunk.samples for chunk in main.chunk_wav_file(path)])
    original, _ = sf.read(str(fixture), dtype="float32")
    np.testing.assert_array_equal(decoded, original)


def test_empty_read_after_wav_validation_fails(wav_session, monkeypatch, caplog):
    _, path, _ = wav_session
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: (np.empty(0), main.TARGET_RATE))
    assert _run_wav(path) != 0
    assert path.name in caplog.text


def test_wav_worker_error_reaches_cli(wav_session, monkeypatch, caplog):
    _, path, _ = wav_session

    def failed_read(*args, **kwargs):
        raise OSError("read interrupted")

    monkeypatch.setattr(sf, "read", failed_read)
    assert _run_wav(path) != 0
    assert path.name in caplog.text
    assert "read interrupted" in caplog.text


def test_asr_startup_error_reaches_cli(wav_session, monkeypatch, caplog):
    _, path, asr = wav_session

    def failed_load(self, device):
        raise RuntimeError("model load failed")

    monkeypatch.setattr(asr, "__init__", failed_load)
    monkeypatch.setattr(main, "ASR_READY_TIMEOUT_S", 0.1, raising=False)
    monkeypatch.setattr(main, "STAGE_JOIN_TIMEOUT_S", 0.1)
    assert _run_wav(path) != 0
    assert "model load failed" in caplog.text


def test_wav_counts_originals_separately(wav_session, ollama_mock):
    config, path, asr = wav_session
    asr.tokens = ["Bonjour à tous."]
    result = main.run_input_wav_pipeline(config, path)
    assert result.metrics.segments_seen == 1
    assert result.metrics.translations_seen == 0
    assert result.metrics.originals_seen == 1
    assert result.metrics.first_segment_to_translation_ms is None
    assert not ollama_mock.load_requests
    assert not ollama_mock.received_chat_requests


def test_shutdown_logs_inflight_translation_and_waits_for_flush(wav_session, ollama_mock, monkeypatch):
    pipeline = main.Pipeline()
    log = TranscriptLogger(True)
    log.open()
    handle = log._file
    flush = handle.flush

    def slow_flush():
        time.sleep(0.8)
        flush()

    monkeypatch.setattr(handle, "flush", slow_flush)
    segments, ui = main.make_segment_queue(), make_ui_queue()
    source = _translated("Hello.", "").source
    pipeline.metrics.pending[id(source)] = source
    pipeline.transcript_logger = log
    pipeline.fanout_thread = main.UiFanoutThread(ui, log, pipeline.metrics)
    pipeline.translator_thread = main.TranslatorThread(segments, ui, "fr")
    ollama_mock.chat_delay_s = 0.2
    pipeline.fanout_thread.start()
    pipeline.translator_thread.start()
    try:
        segments.put(source)
        deadline = time.monotonic() + 2
        while not ollama_mock.received_chat_requests and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ollama_mock.received_chat_requests
    finally:
        pipeline.shutdown()
    assert handle.closed
    text = log.path.read_text(encoding="utf-8")
    assert text.count("Hello.") == text.count("mock translation") == 1


def test_shutdown_does_not_wait_for_blocked_transcript_flush(tmp_path, monkeypatch):
    pipeline = main.Pipeline()
    log = TranscriptLogger(True, directory=tmp_path)
    pipeline.transcript_logger = log
    log.open()
    log.log(_translated("Already saved.", ""))
    entered, release = threading.Event(), threading.Event()
    flush = log._file.flush

    def blocked_flush():
        entered.set()
        release.wait(5)
        flush()

    monkeypatch.setattr(log._file, "flush", blocked_flush)
    ui = make_ui_queue()
    segment = _translated("In progress.", "")
    pipeline.metrics.pending[id(segment.source)] = segment.source
    ui.put(segment)
    pipeline.fanout_thread = main.UiFanoutThread(ui, log, pipeline.metrics)
    pipeline.fanout_thread.start()
    shutdown = threading.Thread(target=pipeline.shutdown, daemon=True)
    try:
        assert entered.wait(2)
        start = time.monotonic()
        shutdown.start()
        shutdown.join(timeout=4)
        assert not shutdown.is_alive()
        assert 2.9 <= time.monotonic() - start < 4
        assert "Already saved." in log.path.read_text(encoding="utf-8")
    finally:
        release.set()
        pipeline.fanout_thread.join(timeout=2)
        if shutdown.ident is not None:
            shutdown.join(timeout=2)
    assert log.path.read_text(encoding="utf-8").count("In progress.") == 1


def test_shutdown_saves_sources_while_translation_is_busy(wav_session, ollama_mock, monkeypatch):
    ollama_mock.chat_delay_s = 3
    pipeline = main.Pipeline()
    pipeline.metrics = main.PipelineMetrics()
    pipeline.transcript_logger = TranscriptLogger(True)
    pipeline.transcript_logger.open()
    handle = pipeline.transcript_logger._file
    write = handle.write

    def slow_write(text):
        time.sleep(0.04)
        return write(text)

    monkeypatch.setattr(handle, "write", slow_write)
    segments = main.make_segment_queue()
    ui = make_ui_queue()
    pipeline.asr_thread = main.AsrSegmenterThread(main.make_audio_queue(), segments, pipeline.metrics)
    pipeline.translator_thread = main.TranslatorThread(segments, ui, "fr")
    pipeline.fanout_thread = main.UiFanoutThread(ui, pipeline.transcript_logger, pipeline.metrics)
    pipeline.asr_thread.start()
    pipeline.translator_thread.start()
    pipeline.fanout_thread.start()
    try:
        pipeline.asr_thread._publish(_translated("Hello.", "").source)
        deadline = time.monotonic() + 3
        while not ollama_mock.received_chat_requests and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ollama_mock.received_chat_requests
        pipeline.asr_thread._publish(_translated("Good morning.", "").source)
        for index in range(30):
            pipeline.asr_thread._publish(_translated(f"Sentence {index}.", "").source)
        start = time.monotonic()
    finally:
        pipeline.shutdown()
    assert time.monotonic() - start < 2
    assert handle.closed
    text = pipeline.transcript_logger.path.read_text(encoding="utf-8")
    assert text.count("Hello.") == text.count("Good morning.") == 1
    for index in range(30):
        assert text.count(f"Sentence {index}.") == 1


@pytest.mark.parametrize("key", ["remote_model", "remote_host"])
def test_remote_tag_blocks_start_before_asr(wav_session, ollama_mock, key):
    config, path, asr = wav_session
    ollama_mock.models = [{"name": config.translation.model, key: "remote"}]
    with pytest.raises(ValueError, match="distant.*remote"):
        main.run_input_wav_pipeline(config, path)
    assert not asr.starts
    assert not ollama_mock.load_requests
    assert not ollama_mock.received_chat_requests


@pytest.mark.parametrize("host", ["0.0.0.0:11434", "0.0.0.0", "0.0.0.0/", "[::]", "http://[::]/"])
def test_wildcard_ollama_bind_keeps_requests_on_loopback(wav_session, monkeypatch, ollama_mock, host):
    config, path, asr = wav_session
    monkeypatch.setenv("OLLAMA_HOST", host)
    asr.tokens = ["Hello everyone."]
    result = main.run_input_wav_pipeline(config, path)
    assert result.metrics.translations_seen == 1
    assert not ollama_mock.load_requests
    assert ollama_mock.received_chat_requests[0]["model"] == config.translation.model


def test_remote_environment_blocks_start_before_asr(wav_session, monkeypatch):
    config, path, asr = wav_session
    monkeypatch.setenv("OLLAMA_HOST", "example.org:11434")
    with pytest.raises(ValueError, match="distante.*remote"):
        main.run_input_wav_pipeline(config, path)
    assert not asr.starts


def test_launcher_leaves_ollama_startup_to_validated_pipeline():
    launcher = (Path(main.__file__).parent / "launch.cmd").read_text(encoding="utf-8")
    assert "ollama serve" not in launcher
    assert "main.py %*" in launcher


# --- WavFeederThread ---------------------------------------------------------


def test_wav_feeder_retries_when_audio_queue_is_full(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(str(path), np.zeros(3 * 1280, dtype=np.float32), main.TARGET_RATE)
    audio = main.make_audio_queue(maxsize=1)
    finished = threading.Event()
    feeder = main.WavFeederThread(path, audio, finished, put_timeout=0.01)
    feeder.start()
    try:
        assert not finished.wait(0.2)
        sizes = [audio.get(timeout=2).samples.size for _ in range(3)]
        assert sizes == [1280, 1280, 1280]
        assert finished.wait(1)
    finally:
        feeder.join(timeout=1)


def test_wav_feeder_thread_pushes_all_chunks_and_sets_end_of_stream(
    tmp_path: Path,
) -> None:
    duration_s = 0.24  # 3 x 80ms blocks at 16 kHz
    n = int(duration_s * main.TARGET_RATE)
    signal = (
        0.1 * np.sin(2 * np.pi * 440 * np.linspace(0, duration_s, n, endpoint=False))
    ).astype(np.float32)
    wav_path = tmp_path / "tone_16k_mono.wav"
    sf.write(str(wav_path), signal, main.TARGET_RATE)

    audio_q: "queue.Queue" = queue.Queue()
    end_of_stream = threading.Event()
    feeder = main.WavFeederThread(wav_path, audio_q, end_of_stream)
    feeder.start()
    feeder.join(timeout=5.0)

    assert not feeder.is_alive()
    assert end_of_stream.is_set()
    total = 0
    while not audio_q.empty():
        total += audio_q.get_nowait().samples.size
    assert total == n


# --- UiFanoutThread ----------------------------------------------------------


def _translated(text: str, translation: str, lang: str = "en") -> TranslatedSegment:
    source = TranscriptSegment(text=text, lang=lang, t_start=0.0, t_end=1.0, final=True)
    return TranslatedSegment(source=source, text=translation, latency_ms=12.0)


def test_ui_fanout_thread_logs_and_forwards_to_overlay_queue(tmp_path: Path) -> None:
    ui_q: "queue.Queue" = queue.Queue()
    overlay_ui_q = make_ui_queue()
    transcript_logger = TranscriptLogger(enabled=True, directory=tmp_path)
    transcript_logger.open()
    handle = transcript_logger._file
    metrics = main.PipelineMetrics()

    fanout = main.UiFanoutThread(
        ui_q, transcript_logger, metrics, overlay_ui_q=overlay_ui_q, poll_timeout=0.02
    )
    fanout.start()
    try:
        seg = _translated("Hello world", "Bonjour le monde")
        ui_q.put(seg)
        forwarded = overlay_ui_q.get(timeout=2.0)
        assert forwarded is seg
    finally:
        fanout.stop()
        fanout.join(timeout=2.0)
    assert handle.closed

    assert fanout.collected == [seg]
    assert metrics.first_translation_at is not None
    assert metrics.translations_seen == 1

    content = transcript_logger.path.read_text(encoding="utf-8")
    assert "Hello world" in content
    assert "Bonjour le monde" in content


def test_full_overlay_queue_keeps_latest_captions():
    ui = make_ui_queue()
    overlay = make_ui_queue(maxsize=2)
    fanout = main.UiFanoutThread(
        ui, TranscriptLogger(False), main.PipelineMetrics(), overlay_ui_q=overlay,
    )
    for text in ("First.", "Second.", "Third."):
        ui.put(_translated(text, ""))
    fanout.start()
    fanout.stop()
    fanout.join(timeout=2)
    assert not fanout.is_alive()
    assert [overlay.get_nowait().source.text for _ in range(2)] == ["Second.", "Third."]


def test_ui_fanout_thread_without_overlay_still_logs(tmp_path: Path) -> None:
    ui_q: "queue.Queue" = queue.Queue()
    transcript_logger = TranscriptLogger(enabled=False, directory=tmp_path)
    transcript_logger.open()  # no-op, disabled
    metrics = main.PipelineMetrics()

    fanout = main.UiFanoutThread(ui_q, transcript_logger, metrics, poll_timeout=0.02)
    fanout.start()
    try:
        seg = _translated("solo", "seul")
        ui_q.put(seg)
        deadline = time.monotonic() + 2.0
        while not fanout.collected and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        fanout.stop()
        fanout.join(timeout=2.0)

    assert fanout.collected == [seg]
    assert transcript_logger.path is None  # disabled logger never opens a file


# --- _wait_until_empty --------------------------------------------------------


def test_wait_until_empty_true_once_drained() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put(1)

    def _drain_soon() -> None:
        time.sleep(0.05)
        q.get_nowait()

    threading.Thread(target=_drain_soon, daemon=True).start()
    assert main._wait_until_empty(q, timeout=2.0) is True


def test_wait_until_empty_false_on_timeout() -> None:
    q: "queue.Queue" = queue.Queue()
    q.put(1)
    assert main._wait_until_empty(q, timeout=0.1) is False


# --- Pipeline.shutdown() idempotency -----------------------------------------


class _FakeStage:
    def __init__(self) -> None:
        self.stop_calls = 0
        self.join_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1

    def join(self, timeout: float | None = None) -> None:
        self.join_calls += 1

    def is_alive(self) -> bool:
        return False


def test_pipeline_shutdown_idempotent(tmp_path: Path) -> None:
    pipeline = main.Pipeline()
    asr_stage = _FakeStage()
    translator_stage = _FakeStage()
    fanout_stage = _FakeStage()
    pipeline.asr_thread = asr_stage  # type: ignore[assignment]
    pipeline.translator_thread = translator_stage  # type: ignore[assignment]
    pipeline.fanout_thread = fanout_stage  # type: ignore[assignment]
    transcript_logger = TranscriptLogger(enabled=True, directory=tmp_path)
    transcript_logger.open()
    handle = transcript_logger._file
    pipeline.transcript_logger = transcript_logger

    pipeline.shutdown()
    assert handle.closed
    pipeline.shutdown()  # must be a no-op the second time

    assert asr_stage.stop_calls == 1
    assert translator_stage.stop_calls == 1
    assert fanout_stage.stop_calls == 1


# --- LiveOverlay: progressive partial VO line (pytest-qt, no GPU) ------------


def _overlay_config(**overrides: object) -> OverlayConfig:
    base = dict(position="bottom-center", font_size=22, click_through=False, history=3)
    base.update(overrides)
    return OverlayConfig(**base)  # type: ignore[arg-type]


def test_live_overlay_shows_partial_line_after_current_segment(qtbot: object) -> None:
    LiveOverlay = main._build_live_overlay_class()
    ui_q = make_ui_queue()
    partial_q: "queue.Queue[str]" = queue.Queue()
    overlay = LiveOverlay(_overlay_config(), ui_q, partial_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    seg = _translated("Bonjour", "Hello")
    ui_q.put(seg)
    qtbot.waitUntil(lambda: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]

    partial_q.put("Comment allez-")
    qtbot.waitUntil(lambda: overlay._partial_text == "Comment allez-", timeout=2000)  # type: ignore[attr-defined]

    texts = [line.text for line in overlay._render_lines]
    assert texts[-1] == "Comment allez-"
    assert "Bonjour" in texts
    assert "Hello" in texts
    overlay.shutdown()


def test_live_overlay_clears_stale_partial_when_final_segment_lands(
    qtbot: object,
) -> None:
    LiveOverlay = main._build_live_overlay_class()
    ui_q = make_ui_queue()
    partial_q: "queue.Queue[str]" = queue.Queue()
    overlay = LiveOverlay(_overlay_config(), ui_q, partial_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    partial_q.put("Bonjour à")
    qtbot.waitUntil(lambda: overlay._partial_text == "Bonjour à", timeout=2000)  # type: ignore[attr-defined]
    assert overlay._render_lines[-1].text == "Bonjour à"  # type: ignore[attr-defined]

    seg = _translated("Bonjour à tous.", "Hello everyone.")
    ui_q.put(seg)
    qtbot.waitUntil(lambda: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]

    assert overlay._partial_text == ""  # type: ignore[attr-defined]
    texts = [line.text for line in overlay._render_lines]
    assert texts.count("Bonjour à") == 0
    overlay.shutdown()


def test_live_overlay_partial_ignored_while_paused(qtbot: object) -> None:
    LiveOverlay = main._build_live_overlay_class()
    ui_q = make_ui_queue()
    partial_q: "queue.Queue[str]" = queue.Queue()
    overlay = LiveOverlay(_overlay_config(), ui_q, partial_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    overlay.show()
    qtbot.waitExposed(overlay)  # type: ignore[attr-defined]

    overlay.toggle_pause()
    partial_q.put("ne doit pas s'afficher")
    qtbot.wait(150)  # type: ignore[attr-defined]

    assert overlay._partial_text == ""  # type: ignore[attr-defined]
    assert not partial_q.empty()
    overlay.shutdown()


# --- cablage du panneau de reglages (roue dentee) --------------------------


class _FakeTranslator:
    """Double du TranslatorThread: enregistre ce que le panneau lui demande."""

    def __init__(self) -> None:
        self.model: str | None = None
        self.context_turns: int | None = None
        self.target_lang: str | None = None
        self.cleared = 0

    def set_model(self, model: str) -> None:
        self.model = model

    def set_context_turns(self, turns: int) -> None:
        self.context_turns = turns

    def set_target_lang(self, lang: str) -> None:
        self.target_lang = lang

    def clear_context(self) -> None:
        self.cleared += 1


def _config_for_panel() -> "main.LiveCapConfig":
    from livecap.config import (
        DevicesConfig,
        LiveCapConfig,
        TranslationConfig,
    )

    return LiveCapConfig(
        target_lang="fr",
        devices=DevicesConfig(loopback="auto", mic="auto"),
        overlay=OverlayConfig(
            position="bottom-center", font_size=22, click_through=False, history=3
        ),
        log_transcript=False,
        translation=TranslationConfig(model="qwen3:4b-instruct", context_turns=0),
    )


@pytest.fixture
def panel_env(qtbot: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Overlay reel + faux translator, avec persistance redirigee vers tmp_path."""
    from livecap.overlay import Overlay

    overlay = Overlay(_config_for_panel().overlay, make_ui_queue(), poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    translator = _FakeTranslator()

    saved: list[dict] = []

    def fake_save(settings: dict, **kwargs: object) -> Path:
        saved.append(settings)
        return tmp_path / "settings.local.yaml"

    monkeypatch.setattr("livecap.config.save_settings_override", fake_save)
    panel = main._wire_settings_panel(overlay, translator, _config_for_panel())
    qtbot.addWidget(panel)  # type: ignore[attr-defined]
    yield overlay, translator, panel, saved
    overlay.shutdown()


def test_gear_signal_opens_and_closes_the_panel(panel_env) -> None:
    overlay, _translator, panel, _saved = panel_env
    assert not panel.isVisible()

    overlay.settings_requested.emit()
    assert panel.isVisible()

    overlay.settings_requested.emit()
    assert not panel.isVisible()


def test_settings_remain_in_task_switcher_when_hotkey_unavailable(qtbot):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QPushButton
    from livecap.overlay import Overlay

    config = replace(_config_for_panel(), overlay=_overlay_config(click_through=True))
    overlay = Overlay(config.overlay, make_ui_queue())
    qtbot.addWidget(overlay)
    overlay._hotkey.close()
    panel = main._wire_settings_panel(overlay, _FakeTranslator(), config)
    qtbot.addWidget(panel)
    overlay.settings_requested.emit()
    assert panel.isVisible()
    assert panel.windowType() == Qt.WindowType.Window
    assert "Alt+Tab" in panel.windowTitle()
    panel.findChildren(QPushButton)[-1].click()
    assert panel.isVisible() and panel.isMinimized()
    panel.showNormal()
    panel.close()
    assert panel.isVisible() and panel.isMinimized()
    panel.showNormal()
    assert panel.isVisible() and not panel.isMinimized()
    panel.hide()
    overlay.shutdown()


def test_panel_model_change_reaches_the_translator(panel_env) -> None:
    _overlay, translator, panel, saved = panel_env

    panel.model_combo.setCurrentIndex(1)

    from livecap.translator import MODEL_CHOICES

    assert translator.model == MODEL_CHOICES[1][0]
    # Changer de modele doit purger l'historique de l'ancien.
    assert translator.cleared == 1
    assert saved, "le changement doit etre persiste"


def test_panel_context_change_reaches_the_translator(panel_env) -> None:
    _overlay, translator, panel, saved = panel_env

    panel.context_spin.setValue(3)

    assert translator.context_turns == 3
    assert saved


def test_panel_lang_change_reaches_the_translator(panel_env) -> None:
    _overlay, translator, panel, saved = panel_env

    panel.lang_combo.setCurrentIndex(panel.lang_combo.findData("en"))

    assert translator.target_lang == "en"
    assert saved


def test_context_change_preserves_small_legacy_font(qtbot, tmp_path, monkeypatch):
    from livecap.overlay import Overlay

    monkeypatch.chdir(tmp_path)
    Path("settings.local.yaml").write_text("overlay:\n  font_size: 6\n", encoding="utf-8")
    Path("config.yaml").write_bytes((Path(main.__file__).parent / "config.yaml").read_bytes())
    config = main.load_config()
    overlay = Overlay(config.overlay, make_ui_queue())
    qtbot.addWidget(overlay)
    pixels = overlay._font.pixelSize()
    panel = main._wire_settings_panel(overlay, _FakeTranslator(), config)
    qtbot.addWidget(panel)
    panel.context_spin.setValue(3)
    saved = main.load_config()
    assert saved.translation.context_turns == 3
    assert not saved.overlay.legacy_points
    assert saved.overlay.font_size == pixels
    overlay.shutdown()


def test_settings_allow_96_pixel_captions(panel_env):
    overlay, _, panel, saved = panel_env
    assert panel.font_spin.maximum() == 96
    panel.font_spin.setValue(96)
    assert overlay._font.pixelSize() == saved[-1]["overlay"]["font_size"] == 96


def test_panel_font_change_reaches_the_overlay(panel_env) -> None:
    overlay, _translator, panel, saved = panel_env

    panel.font_spin.setValue(30)

    assert overlay._font.pixelSize() == 30
    assert saved


def test_panel_reset_button_clears_manual_geometry(panel_env) -> None:
    overlay, _translator, panel, _saved = panel_env
    overlay.move(400, 300)
    overlay._remember_manual_anchor()
    overlay._manual_size = (500, 200)

    panel.reset_geometry_requested.emit()

    assert overlay._manual_anchor is None
    assert overlay._manual_size is None


def test_failed_persistence_does_not_break_the_setting(
    panel_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un disque plein ne doit pas empecher le reglage de s'appliquer.

    Le compteur d'appels n'est pas decoratif: sans lui, ce test passe meme
    si la sauvegarde n'est jamais tentee (verifie en cassant volontairement
    la resolution de save_settings_override), donc il n'assurerait rien.
    """
    _overlay, translator, panel, _saved = panel_env
    calls: list[dict] = []

    def boom(settings: dict, **kwargs: object) -> Path:
        calls.append(settings)
        raise OSError("disque plein")

    monkeypatch.setattr("livecap.config.save_settings_override", boom)

    panel.context_spin.setValue(2)

    assert calls, "la sauvegarde doit avoir ete tentee"
    # L'OSError est absorbee: le reglage reste applique.
    assert translator.context_turns == 2


def test_readme_documents_inherited_sizes_above_the_pixel_limit():
    readme = (Path(main.__file__).parent / "README.md").read_text(encoding="utf-8")
    row = next(line for line in readme.splitlines() if line.startswith("| Taille du texte"))
    assert "96 px" in row
    assert "tailles héritées" in row
    assert "inherited sizes" in row


def test_readme_distinguishes_model_check_and_chat_timeouts():
    readme = (Path(main.__file__).parent / "README.md").read_text(encoding="utf-8")
    assert "`/api/tags` (2 secondes)" in readme
    assert "`/api/chat` (5 secondes)" in readme
    assert "`/api/tags` (2 seconds)" in readme
    assert "`/api/chat` (5 seconds)" in readme


def test_desktop_shortcut_uses_portable_paths():
    readme = (Path(main.__file__).parent / "README.md").read_text(encoding="utf-8")
    script = readme.split("```powershell", 1)[1].split("```", 1)[0]
    assert "\t" not in script and "\x07" not in script
    assert "$s.TargetPath = Join-Path $root 'launch.cmd'" in script
    assert "$s.WorkingDirectory = $root" in script
    assert r"$s.IconLocation = Join-Path $root 'assets\livecap.ico'" in script
