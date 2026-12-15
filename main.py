"""LiveCap Local entry point: wires capture -> asr+segmenter -> translator ->
overlay through the three CONTRACT.md queues, one thread per stage, plus a
``--input-wav`` mode that short-circuits capture for the scripted E2E test.

Pipeline (see CONTRACT.md for the full interface reference)::

    [AudioCapture | WavFeederThread] --AudioChunk--> audio_q
        --> AsrSegmenterThread (KyutaiStreamingAsr + Segmenter) --TranscriptSegment--> segment_q
        --> TranslatorThread (livecap.translator) --TranslatedSegment--> ui_q
        --> UiFanoutThread --> TranscriptLogger + overlay_ui_q --> LiveOverlay (Qt main thread)

Design notes not obvious from the code alone:

- Every module in livecap/ (capture, asr, segmenter, translator, overlay,
  config, contract) is imported, never redefined. The only new pipeline
  code lives here and in ``livecap/translog.py``.
- ``ui_q`` (the real CONTRACT.md queue, written by TranslatorThread) has
  exactly one consumer: ``UiFanoutThread``. It logs the transcript (if
  enabled) and re-publishes each item onto a *second*, main.py-owned queue
  (``overlay_ui_q``) that ``Overlay``/``LiveOverlay`` polls on the Qt main
  thread. This keeps overlay.py's single-consumer ``ui_q`` polling design
  intact (it never needs to know about logging) while still letting
  main.py observe every segment exactly once.
- Progressive VO (Segmenter's ``on_partial`` callback, CONTRACT.md line 37:
  partials must never reach ``segment_q``): the callback runs on
  AsrSegmenterThread and pushes plain strings onto a bounded, drop-oldest
  ``partial_q``. ``LiveOverlay`` (below) subclasses ``Overlay`` to add a
  *second* QTimer that drains ``partial_q`` and appends one extra render
  line -- it never touches ``Overlay``'s own ``ui_q``/history logic, so
  overlay.py itself is untouched.
- ``--input-wav`` reuses ``audio_q`` (via ``WavFeederThread``) instead of
  bypassing the queue layer entirely, so the same ``AsrSegmenterThread`` /
  ``TranslatorThread`` / ``UiFanoutThread`` code path is exercised as in
  live mode -- this is a real pipeline integration test, not a separate
  one-off transcription script. Only ``AudioCapture`` (the WASAPI capture
  module, task 2) is short-circuited, per the PRD.
- End-of-stream (wav mode) is a ``threading.Event`` (``end_of_stream``)
  shared between the feeder and AsrSegmenterThread, not a sentinel smuggled
  through ``audio_q`` -- ``audio_q`` stays strictly ``Queue[AudioChunk]``
  per CONTRACT.md. The same flush code path also runs on Ctrl+C/window
  close. Finalized sources still awaiting translation are logged on cancellation.
- Ctrl+C under a running Qt event loop: CPython only delivers a signal
  between bytecode instructions, and Qt's C++ event loop blocks there
  indefinitely. The fix is the standard documented idiom -- a short-period
  QTimer polling the pipeline forces the interpreter back into
  bytecode regularly so the SIGINT handler actually runs. See
  https://machinekoder.com/how-to-not-shoot-yourself-in-the-foot-using-python-qt/
  and https://riverbankcomputing.com/pipermail/pyqt/2015-March/035673.html.
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

# Must be set before any torch/moshi import. livecap/asr.py already sets
# this (os.environ.setdefault) as soon as it is imported, but main.py is the
# actual process entry point, so set it here too, before importing
# livecap.asr, per CONTRACT.md's "a poser dans le code ... pas seulement
# dans le launcher" -- defense in depth, not a duplicate requirement.
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import numpy as np
import soundfile as sf

from livecap.asr import AsrToken, KyutaiStreamingAsr
from livecap.capture import (
    BLOCK_MS,
    TARGET_RATE,
    AudioCapture,
    CaptureError,
    resample_mono_to_16k,
)
from livecap.config import ConfigError, LiveCapConfig, load_config
from livecap.contract import (
    AudioChunk,
    PipelineThread,
    TranscriptSegment,
    TranslatedSegment,
    make_audio_queue,
    make_segment_queue,
    make_ui_queue,
)
from livecap.segmenter import Segmenter
from livecap.translator import TRANSCRIPTION_ONLY_MESSAGE, RemoteOllamaError, TranslatorThread
from livecap.translog import TranscriptLogger

logger = logging.getLogger("livecap.main")

DEFAULT_CONFIG_PATH = "config.yaml"
STAGE_JOIN_TIMEOUT_S = 0.6  # Cancellation only. File completion has no deadline.
DRAIN_POLL_INTERVAL_S = 0.05
PARTIAL_QUEUE_MAXSIZE = 8


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Sous-titres et traduction sur cet ordinateur / On-device captions and translation",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"chemin du fichier config.yaml (defaut: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--input-wav",
        default=None,
        metavar="FICHIER.wav",
        help=(
            "court-circuite la capture WASAPI : decoupe ce fichier wav en "
            "AudioChunk de 80 ms et le rejoue dans le pipeline (asr.flush() "
            "en fin de fichier). Utilise par l'E2E scripte."
        ),
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="mode headless (sans fenetre PyQt6) : pour l'E2E scripte / debogage sans GPU d'affichage.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="device torch pour le modele ASR (defaut: cuda)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="niveau de log (defaut: INFO)",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Pipeline metrics (returned to callers -- main() CLI and tests/test_e2e.py)
# ---------------------------------------------------------------------------


@dataclass
class PipelineMetrics:
    """Observability collected while the pipeline runs.

    ``first_segment_to_translation_ms`` is the PRD/task-6-requested latency:
    time between the first stabilized TranscriptSegment reaching segment_q
    and the first nonempty translation reaching ui_q. ``None`` until both have
    happened at least once.
    """

    first_final_segment_at: float | None = None
    first_translation_at: float | None = None
    segments_seen: int = 0
    translations_seen: int = 0
    originals_seen: int = 0
    # Keep finalized sources until logged, including the in-flight HTTP request.
    pending: dict[int, TranscriptSegment] = field(default_factory=dict)

    @property
    def first_segment_to_translation_ms(self) -> float | None:
        if self.first_final_segment_at is None or self.first_translation_at is None:
            return None
        return (self.first_translation_at - self.first_final_segment_at) * 1000.0


@dataclass
class PipelineResult:
    """Returned by run_input_wav_pipeline() for callers (CLI, test_e2e.py)."""

    metrics: PipelineMetrics
    transcript_path: Path | None
    translated_segments: list[TranslatedSegment] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 1 (asr.py + segmenter.py): AsrSegmenterThread
# ---------------------------------------------------------------------------


class AsrSegmenterThread(PipelineThread):
    """Consumes audio_q, runs KyutaiStreamingAsr + Segmenter, produces
    TranscriptSegment onto segment_q.

    The model (KyutaiStreamingAsr) is constructed inside run(), not
    __init__, so building this object (e.g. for argument-parsing tests) is
    cheap and does not touch the GPU.

    Shutdown/end-of-stream share one code path: the loop exits either when
    stop() was called (live mode: Ctrl+C / window close) or when
    end_of_stream is set AND audio_q has been fully drained (--input-wav
    mode, set by WavFeederThread once every chunk has been pushed). Either
    way, a final asr.flush() + segmenter.flush() runs once before the
    thread exits, so trailing speech is never silently dropped.
    """

    def __init__(
        self,
        audio_q: "queue.Queue[AudioChunk]",
        segment_q: "queue.Queue[TranscriptSegment]",
        metrics: PipelineMetrics,
        *,
        on_partial: Callable[[str], None] | None = None,
        device: str = "cuda",
        poll_timeout: float = 0.1,
        end_of_stream: threading.Event | None = None,
    ) -> None:
        super().__init__(target=self._work, name="AsrSegmenterThread", daemon=True)
        self._audio_q = audio_q
        self._segment_q = segment_q
        self._metrics = metrics
        self._on_partial = on_partial
        self._device = device
        self._poll_timeout = poll_timeout
        self._end_of_stream = end_of_stream
        self._stop_event = threading.Event()
        # Set once KyutaiStreamingAsr has finished loading (~2-5 s cold,
        # confirmed while integrating this thread with WavFeederThread: an
        # audio producer that starts before this event is set fills the
        # bounded audio_q and starts dropping chunks -- real audio loss, not
        # a live-capture "stale chunk" tradeoff. Producers (WavFeederThread,
        # AudioCapture) must wait on this before their own start().
        self.ready = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def _work(self) -> None:
        asr = KyutaiStreamingAsr(device=self._device)
        segmenter = Segmenter(on_partial=self._on_partial)
        self.ready.set()
        try:
            while True:
                try:
                    chunk = self._audio_q.get(timeout=self._poll_timeout)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    if (
                        self._end_of_stream is not None
                        and self._end_of_stream.is_set()
                        and self._audio_q.empty()
                    ):
                        break
                    continue
                self._process_tokens(asr.push_chunk(chunk), segmenter)
                if self._stop_event.is_set():
                    break
            # Final flush: drains the model's internal audio_delay_seconds
            # and stabilizes any pending buffered text (see asr.py / segmenter.py).
            self._process_tokens(asr.flush(), segmenter)
            final = segmenter.flush(time.monotonic())
            if final is not None:
                self._publish(final)
        finally:
            logger.info("Reconnaissance terminée / Recognition stopped")

    def _process_tokens(self, tokens: list[AsrToken], segmenter: Segmenter) -> None:
        for token in tokens:
            segment = segmenter.feed(token)
            if segment is not None:
                self._publish(segment)

    def _publish(self, segment: TranscriptSegment) -> None:
        if self._metrics.first_final_segment_at is None:
            self._metrics.first_final_segment_at = time.monotonic()
        self._metrics.segments_seen += 1
        self._metrics.pending[id(segment)] = segment
        while not self._stop_event.is_set():
            try:
                self._segment_q.put(segment, timeout=self._poll_timeout)
                return
            except queue.Full:
                continue


# ---------------------------------------------------------------------------
# --input-wav feeder (bypasses AudioCapture, per the PRD)
# ---------------------------------------------------------------------------


def _check_wav_extent(path: Path) -> None:
    # libsndfile can silently clip a declared data chunk to the available frames.
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(12)
        if header[:4] == b"riff":
            # Wave64 stores the total file size after its 16-byte RIFF identifier.
            stream.seek(16)
            if int.from_bytes(stream.read(8), "little") > size:
                raise ValueError("Wave64 tronqué / Truncated Wave64")
            return
        if header[:4] not in (b"RIFF", b"RIFX", b"RF64") or header[8:] != b"WAVE":
            return  # Leave other containers to libsndfile.
        # eSpeak NG leaves both placeholder lengths in its 44-byte stdout header.
        if header[:8] == b"RIFF\x24\xf0\xff\x7f":
            stream.seek(36)
            if stream.read(8) == b"data\x00\xf0\xff\x7f":
                return
            stream.seek(12)
        order = "big" if header[:4] == b"RIFX" else "little"
        # FFmpeg cannot backfill RIFF and data sizes on a non-seekable pipe.
        streamed = header[:8] == b"RIFF\xff\xff\xff\xff"
        end = size if streamed else 8 + int.from_bytes(header[4:8], order)
        rf64_data_size = None
        if header[:4] == b"RF64":
            ds64 = stream.read(24)
            if len(ds64) < 24 or ds64[:4] != b"ds64" or int.from_bytes(ds64[4:8], order) < 28:
                raise ValueError("En-tête RF64 invalide / Invalid RF64 header")
            end = 8 + int.from_bytes(ds64[8:16], order)
            rf64_data_size = int.from_bytes(ds64[16:24], order)
            stream.seek(12)
        if end > size:
            raise ValueError("WAV tronqué / Truncated WAV")
        while stream.tell() + 8 <= end:
            chunk = stream.read(8)
            length = int.from_bytes(chunk[4:], order)
            if chunk[:4] == b"data":
                if streamed and length == 0xFFFFFFFF:
                    return
                if rf64_data_size is not None:
                    length = rf64_data_size
            if len(chunk) != 8 or stream.tell() + length > size:
                raise ValueError("Bloc WAV tronqué / Truncated WAV chunk")
            stream.seek(length + length % 2, 1)


def chunk_wav_file(wav_path: str | Path, block_ms: int = BLOCK_MS) -> list[AudioChunk]:
    """Read a wav file and slice it into <= block_ms AudioChunk, 16 kHz mono.

    Downmixes multi-channel audio (mean across channels, matching
    livecap.capture's own downmix policy) and resamples via
    livecap.capture.resample_mono_to_16k if the file isn't already 16 kHz
    (the two POC reference wavs are already 16 kHz mono, per
    tests/test_asr_integration.py's own assertion, so this is a defensive
    path for any other wav a user might pass to --input-wav).
    """
    samples, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        raise OSError(f"WAV sans audio / WAV contains no audio: {wav_path}")
    if samples.ndim > 1:
        samples = samples.mean(axis=1).astype(np.float32)
    if sample_rate != TARGET_RATE:
        samples = resample_mono_to_16k(samples, sample_rate)

    frame_size = max(1, int(TARGET_RATE * block_ms / 1000))
    chunks: list[AudioChunk] = []
    t = time.monotonic()
    for start in range(0, samples.size, frame_size):
        block = samples[start : start + frame_size]
        chunks.append(AudioChunk(samples=block, timestamp=t))
        t += block.size / TARGET_RATE
    return chunks


class WavFeederThread(PipelineThread):
    """Pushes chunk_wav_file(wav_path) onto audio_q, then sets end_of_stream.

    Runs as fast as the bounded audio_q allows (blocking put, providing
    natural backpressure against AsrSegmenterThread) rather than pacing
    itself to real time -- this is a file replay for testing/analysis, not
    a live capture, so there is no reason to wait out the file's actual
    duration.
    """

    def __init__(
        self,
        wav_path: str | Path,
        audio_q: "queue.Queue[AudioChunk]",
        end_of_stream: threading.Event,
        *,
        put_timeout: float = 0.1,
    ) -> None:
        super().__init__(target=self._work, name="WavFeederThread", daemon=True)
        self._stop_event = threading.Event()
        self._wav_path = wav_path
        self._audio_q = audio_q
        self._end_of_stream = end_of_stream
        self._put_timeout = put_timeout

    def stop(self) -> None:
        self._stop_event.set()

    def _work(self) -> None:
        try:
            self._feed()
        finally:
            self._end_of_stream.set()

    def _feed(self) -> None:
        chunks = chunk_wav_file(self._wav_path)
        logger.info(
            "Wav %s decoupe en %d chunks de %d ms.",
            self._wav_path,
            len(chunks),
            BLOCK_MS,
        )
        for chunk in chunks:
            while not self._stop_event.is_set():
                try:
                    self._audio_q.put(chunk, timeout=self._put_timeout)
                    break
                except queue.Full:
                    continue
            else:
                return


# ---------------------------------------------------------------------------
# Stage 3: UI fan-out (single ui_q consumer: logs, forwards to the overlay)
# ---------------------------------------------------------------------------


class UiFanoutThread(PipelineThread):
    """Sole consumer of the real ui_q: logs the transcript and re-publishes
    each TranslatedSegment onto overlay_ui_q (if the overlay is enabled).

    Also records PipelineMetrics.first_translation_at and appends to
    ``collected`` (used by tests/test_e2e.py to inspect every segment
    without re-parsing the transcript file).
    """

    def __init__(
        self,
        ui_q: "queue.Queue[TranslatedSegment]",
        transcript_logger: TranscriptLogger,
        metrics: PipelineMetrics,
        *,
        overlay_ui_q: "queue.Queue[TranslatedSegment] | None" = None,
        poll_timeout: float = 0.1,
    ) -> None:
        super().__init__(target=self._work, name="UiFanoutThread", daemon=True)
        self._ui_q = ui_q
        self._transcript_logger = transcript_logger
        self._metrics = metrics
        self._forward = _make_bounded_putter(overlay_ui_q) if overlay_ui_q is not None else None
        self._poll_timeout = poll_timeout
        self._stop_event = threading.Event()
        self.collected: list[TranslatedSegment] = []

    def stop(self) -> None:
        self._stop_event.set()

    def _work(self) -> None:
        # Keep all file operations on the daemon, including cancellation cleanup.
        with self._transcript_logger:
            self._drain()
            self._transcript_logger.log_many(
                TranslatedSegment(source, "", 0.0) for source in self._metrics.pending.copy().values()
            )
        logger.info("Journalisation terminée / Logging stopped")

    def _drain(self) -> None:
        while True:
            try:
                segment = self._ui_q.get(timeout=self._poll_timeout)
            except queue.Empty:
                if self._stop_event.is_set() and self._ui_q.empty():
                    break
                continue
            if segment.text.strip():
                if self._metrics.first_translation_at is None:
                    self._metrics.first_translation_at = time.monotonic()
                self._metrics.translations_seen += 1
            else:
                self._metrics.originals_seen += 1
            self.collected.append(segment)
            self._transcript_logger.log(segment)
            self._metrics.pending.pop(id(segment.source), None)
            if self._forward is not None:
                self._forward(segment)


# ---------------------------------------------------------------------------
# Overlay integration (LiveOverlay subclasses Overlay -- overlay.py is
# imported and extended, never modified; see module docstring)
# ---------------------------------------------------------------------------


_Item = TypeVar("_Item")


def _make_bounded_putter(q: queue.Queue[_Item]) -> Callable[[_Item], None]:
    """Keep the most recent display items even when the overlay is paused."""

    def _put(text: _Item) -> None:
        try:
            q.put_nowait(text)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(text)
            except queue.Full:
                pass

    return _put


def _build_live_overlay_class():
    """Returns the LiveOverlay class. Defined lazily inside a function so
    that importing main.py (e.g. from tests/test_main.py, or --no-overlay
    runs) never requires PyQt6 to construct a QApplication/display -- only
    --no-overlay=False code paths import PyQt6 at all."""
    from PyQt6.QtCore import QTimer
    from PyQt6.QtGui import QColor

    from livecap.overlay import (
        CURRENT_ALPHA,
        DEFAULT_PAUSE_SHORTCUT,
        DEFAULT_POLL_INTERVAL_MS,
        VO_COLOR,
        Overlay,
        _RenderLine,
    )

    class LiveOverlay(Overlay):
        """Overlay (task 5) + a progressive VO partial line fed by
        Segmenter.on_partial via partial_q (see module docstring)."""

        def __init__(
            self,
            config,
            ui_q,
            partial_q,
            poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
            pause_shortcut: str = DEFAULT_PAUSE_SHORTCUT,
            parent=None,
        ) -> None:
            # Set before super().__init__(): Overlay.__init__ (base class,
            # task 5) calls self._relayout() -> self._build_render_lines()
            # as its last step, which dispatches to THIS subclass's override
            # below -- so _partial_text must already exist by then, or that
            # first call raises AttributeError.
            self._partial_q = partial_q
            self._partial_text = ""
            super().__init__(
                config,
                ui_q,
                poll_interval_ms=poll_interval_ms,
                pause_shortcut=pause_shortcut,
                parent=parent,
            )
            self._partial_timer = QTimer(self)
            self._partial_timer.setInterval(poll_interval_ms)
            self._partial_timer.timeout.connect(self._poll_partial_queue)
            self._partial_timer.start()

        def _poll_partial_queue(self) -> None:
            if self._paused:
                return
            latest = None
            updated = False
            while True:
                try:
                    latest = self._partial_q.get_nowait()
                except queue.Empty:
                    break
                updated = True
            if updated:
                self._partial_text = latest or ""
                self._relayout()
                self.update()

        def _poll_ui_queue(self) -> None:
            before = self._current
            super()._poll_ui_queue()
            if self._current is not before and self._partial_text:
                # A stabilized segment just landed: the progressive partial
                # line it was built from is now stale (its final text is in
                # _current), so drop it to avoid rendering a duplicate line.
                self._partial_text = ""
                self._relayout()
                self.update()

        def _build_render_lines(self) -> list:
            lines = super()._build_render_lines()
            if self._partial_text:
                color = QColor(VO_COLOR)
                color.setAlpha(CURRENT_ALPHA)
                lines.append(_RenderLine(self._partial_text, color))
            return lines

        def shutdown(self) -> None:
            self._partial_timer.stop()
            super().shutdown()

    return LiveOverlay


def _wire_settings_panel(overlay, translator_thread, config):
    """Build the gear panel and connect it to the live pipeline.

    Every change is applied immediately (translator setters are thread-safe,
    the overlay font is a Qt-thread call) and then persisted to
    settings.local.yaml. A failed save is logged, never fatal: the setting is
    already in effect, only its persistence was lost.

    Returns the panel, which the caller must keep referenced -- it is a
    top-level widget with no Qt parent, so dropping the reference would let
    Python garbage-collect it and the gear button would open nothing.
    """
    from livecap import config as config_module
    from livecap.settings_panel import SettingsPanel

    panel = SettingsPanel(
        model=config.translation.model,
        context_turns=config.translation.context_turns,
        target_lang=config.target_lang,
        font_size=overlay._font.pixelSize(),
        taskbar_fallback=not overlay._hotkey.registered and (
            sys.platform == "win32" or config.overlay.click_through
        ),
    )
    # A legacy point size may fall outside either end of the pixel range.
    pixels = overlay._font.pixelSize()
    panel.font_spin.setRange(
        min(pixels, panel.font_spin.minimum()), max(pixels, panel.font_spin.maximum())
    )
    panel.font_spin.setValue(pixels)

    def persist() -> None:
        try:
            # Resolved through the module on every call, not bound once at
            # import: that keeps the save point patchable in tests, and a
            # test that cannot substitute this call would silently assert
            # nothing.
            config_module.save_settings_override(panel.current_settings())
        except (OSError, ConfigError) as exc:
            logger.warning(
                "Reglage applique mais non enregistre (%s): %s", type(exc).__name__, exc
            )

    def on_model(model: str) -> None:
        try:
            translator_thread.set_model(model)
        except RemoteOllamaError as exc:
            from PyQt6.QtCore import QSignalBlocker
            from PyQt6.QtWidgets import QMessageBox

            with QSignalBlocker(panel.model_combo):
                panel.model_combo.setCurrentIndex(
                    panel.model_combo.findData(translator_thread.model)
                )
            panel.model_hint.setText(str(exc))
            QMessageBox.warning(panel, "LiveCap Local", str(exc))
            return
        # The dialogue history was produced by the previous model; a different
        # model should not be primed with another one's phrasing.
        translator_thread.clear_context()
        persist()

    def on_context(turns: int) -> None:
        translator_thread.set_context_turns(turns)
        persist()

    def on_lang(lang: str) -> None:
        translator_thread.set_target_lang(lang)
        persist()

    def on_font(size: int) -> None:
        overlay.set_font_size(size)
        persist()

    panel.model_changed.connect(on_model)
    panel.context_turns_changed.connect(on_context)
    panel.target_lang_changed.connect(on_lang)
    panel.font_size_changed.connect(on_font)
    panel.reset_geometry_requested.connect(overlay.reset_position)

    def toggle_panel() -> None:
        if panel.isVisible() and not panel.isMinimized():
            panel.close()
        else:
            if panel.isMinimized():
                panel.showNormal()
            panel.show_next_to(overlay)
            panel.activateWindow()
            panel.model_combo.setFocus()

    overlay.settings_requested.connect(toggle_panel)
    # Qt.Tool popups are not closed by the app quitting on their own.
    overlay.close_requested.connect(panel.hide)
    return panel


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


class Pipeline:
    """Owns every stage's handle and runs the shutdown sequence exactly
    once (idempotent -- may be triggered by SIGINT, Qt's aboutToQuit, and
    the normal end-of-run path)."""

    def __init__(self) -> None:
        self.capture: AudioCapture | None = None
        self._capture_shutdown: PipelineThread | None = None
        self.wav_feeder: WavFeederThread | None = None
        self.asr_thread: AsrSegmenterThread | None = None
        self.translator_thread: TranslatorThread | None = None
        self.fanout_thread: UiFanoutThread | None = None
        self.transcript_logger: TranscriptLogger | None = None
        self.metrics = PipelineMetrics()
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

    def configure(
        self,
        config: LiveCapConfig,
        wav_path: str | Path | None,
        device: str,
        *,
        overlay_ui_q: queue.Queue[TranslatedSegment] | None = None,
        on_partial: Callable[[str], None] | None = None,
    ) -> None:
        if wav_path is not None:
            if not Path(wav_path).is_file():
                raise FileNotFoundError(f"WAV introuvable / WAV not found: {wav_path}")
            try:
                _check_wav_extent(Path(wav_path))
                info = sf.info(str(wav_path))
            except (OSError, RuntimeError, ValueError) as exc:
                raise OSError(f"WAV illisible / Unreadable WAV: {wav_path} ({exc})") from exc
            if info.frames <= 0:
                raise OSError(f"WAV sans audio / WAV contains no audio: {wav_path}")

        audio_q = make_audio_queue()
        segment_q = make_segment_queue()
        ui_q = make_ui_queue()
        self.translator_thread = TranslatorThread(
            segment_q, ui_q, target_lang=config.target_lang,
            model=config.translation.model, context_turns=config.translation.context_turns,
            live=wav_path is None,
        )
        # Keep the initial Ollama availability check interruptible.
        preparation = PipelineThread(
            target=self.translator_thread.prepare, name="OllamaPreparation", daemon=True
        )
        preparation.start()
        while preparation.is_alive():
            preparation.join(timeout=DRAIN_POLL_INTERVAL_S)
        if preparation.error is not None:
            raise preparation.error
        self.transcript_logger = TranscriptLogger(config.log_transcript)
        self.fanout_thread = UiFanoutThread(
            ui_q, self.transcript_logger, self.metrics, overlay_ui_q=overlay_ui_q
        )
        end_of_stream = None
        if wav_path is None:
            self.capture = AudioCapture(config.devices, audio_q)
        else:
            end_of_stream = threading.Event()
            self.wav_feeder = WavFeederThread(wav_path, audio_q, end_of_stream)
        self.asr_thread = AsrSegmenterThread(
            audio_q, segment_q, self.metrics, device=device,
            end_of_stream=end_of_stream, on_partial=on_partial,
        )
        self._producer_started = False

    def start(self) -> None:
        self.fanout_thread.start()
        self.translator_thread.start()
        self.asr_thread.start()

    def check_errors(self) -> None:
        for stage in (
            self.wav_feeder, self.asr_thread, self.translator_thread,
            self.fanout_thread, self.capture, self._capture_shutdown,
        ):
            if stage is not None and stage.error is not None:
                raise RuntimeError(f"{type(stage).__name__}: {stage.error}") from stage.error

    def advance(self) -> bool:
        """Poll from Python or Qt. Only a terminated producer can signal completion."""
        self.check_errors()
        if not self._producer_started and self.asr_thread.ready.is_set():
            if self.wav_feeder is not None:
                self.wav_feeder.start()
            else:
                self.capture.start()
            self._producer_started = True

        if self.wav_feeder is None or not self._producer_started:
            return False
        if self.wav_feeder.is_alive() or self.asr_thread.is_alive():
            return False
        self.translator_thread.finish()
        if self.translator_thread.is_alive():
            return False
        self.fanout_thread.stop()
        if self.fanout_thread.is_alive():
            return False
        self.check_errors()
        return True

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
        if self.capture is not None:
            # A device driver may block indefinitely in stop_stream or terminate.
            self._capture_shutdown = PipelineThread(
                target=self.capture.stop, name="CaptureShutdown", daemon=True
            )
            self._capture_shutdown.start()
        for stage in (
            self.wav_feeder, self.asr_thread, self.translator_thread, self.fanout_thread,
            self._capture_shutdown,
        ):
            if stage is None or (isinstance(stage, threading.Thread) and stage.ident is None):
                continue
            if stage is not self._capture_shutdown:
                stage.stop()
            timeout = 3.0 if stage is self.fanout_thread else STAGE_JOIN_TIMEOUT_S
            stage.join(timeout=timeout if stage.is_alive() else None)
            if stage.is_alive():
                logger.warning("Arrêt différé / Still stopping: %s", stage.name)
        # An unopened or already stopped fan-out cannot be holding the file lock.
        if self.transcript_logger is not None and (
            self.fanout_thread is None or not self.fanout_thread.is_alive()
        ):
            self.transcript_logger.close()


def _wait_until_empty(q: "queue.Queue", timeout: float) -> bool:
    """Poll q.empty() until True or timeout. Returns whether it drained."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if q.empty():
            return True
        time.sleep(DRAIN_POLL_INTERVAL_S)
    return q.empty()


def run_input_wav_pipeline(
    config: LiveCapConfig,
    wav_path: str | Path,
    *,
    device: str = "cuda",
) -> PipelineResult:
    """Runs the full pipeline against one wav file, headless, and returns
    once every stage has drained -- used by the CLI (--input-wav
    --no-overlay) and directly imported by tests/test_e2e.py for
    deterministic, non-CLI control over a single run.

    Always headless/synchronous (no Qt event loop): manual visual
    verification of --input-wav against the real overlay is a separate,
    independent code path, run_with_overlay() below.
    """
    pipeline = Pipeline()
    pipeline.configure(config, wav_path, device)
    try:
        pipeline.start()
        while not pipeline.advance():
            time.sleep(DRAIN_POLL_INTERVAL_S)
    finally:
        pipeline.shutdown()
    return PipelineResult(
        metrics=pipeline.metrics,
        transcript_path=pipeline.transcript_logger.path,
        translated_segments=pipeline.fanout_thread.collected,
    )


def run_with_overlay(
    config: LiveCapConfig, *, input_wav: str | None, device: str
) -> int:
    """Live/overlay mode: builds the Qt app + LiveOverlay, wires SIGINT and
    window-close to Pipeline.shutdown(), and runs the Qt event loop on the
    main thread (PyQt6 requires this -- see overlay.py's own docstring)."""
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    LiveOverlay = _build_live_overlay_class()

    overlay_ui_q = make_ui_queue(maxsize=max(32, config.overlay.history + 1))
    partial_q: "queue.Queue[str]" = queue.Queue(maxsize=PARTIAL_QUEUE_MAXSIZE)
    on_partial = _make_bounded_putter(partial_q)
    pipeline = Pipeline()
    pipeline.configure(
        config, input_wav, device, overlay_ui_q=overlay_ui_q,
        on_partial=on_partial,
    )
    app = QApplication.instance() or QApplication(sys.argv[:1])
    overlay = LiveOverlay(config.overlay, overlay_ui_q, partial_q)
    if pipeline.translator_thread.transcription_only:
        overlay.set_status(TRANSCRIPTION_ONLY_MESSAGE)
    settings_panel = _wire_settings_panel(overlay, pipeline.translator_thread, config)
    overlay.close_requested.connect(app.quit)

    interrupted = False
    finished = False
    failure = None

    def interrupt(*_args: object) -> None:
        nonlocal interrupted
        interrupted = True

    def show_overlay() -> None:
        overlay.show()
        if settings_panel._taskbar_fallback:
            overlay.settings_requested.emit()

    def poll() -> None:
        nonlocal failure, finished
        try:
            overlay.set_status(
                TRANSCRIPTION_ONLY_MESSAGE if pipeline.translator_thread.transcription_only else ""
            )
            if interrupted:
                settings_panel.hide()
                app.quit()
            elif not finished and pipeline.advance():
                on_partial("")  # A paused overlay may still hold the final partial.
                pipeline.shutdown()
                finished = True
            elif input_wav is None and pipeline._producer_started and not overlay.isVisible():
                show_overlay()
        except Exception as exc:
            failure = exc
            settings_panel.hide()
            app.quit()

    previous = signal.signal(signal.SIGINT, interrupt)
    timer = QTimer()
    timer.timeout.connect(poll)
    try:
        pipeline.start()
        if input_wav is not None:
            show_overlay()
        timer.start(int(DRAIN_POLL_INTERVAL_S * 1000))
        exit_code = app.exec()
    finally:
        signal.signal(signal.SIGINT, previous)
        timer.stop()
        settings_panel.hide()
        overlay.shutdown()
        pipeline.shutdown()
    if failure is not None:
        raise failure
    pipeline.check_errors()
    return 130 if interrupted else exit_code


def run(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code (0 success)."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error("Configuration invalide (%s): %s", args.config, exc)
        return 1

    try:
        if not args.no_overlay:
            return run_with_overlay(config, input_wav=args.input_wav, device=args.device)
        if not args.input_wav:
            logger.error("--no-overlay exige / requires --input-wav")
            return 1
        result = run_input_wav_pipeline(config, args.input_wav, device=args.device)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, CaptureError) as exc:
        logger.error("Échec / Failed (%s): %s", args.input_wav or "LiveCap", exc)
        return 1

    logger.info(
        "Terminé / Done. %d transcrits / transcribed, %d traduits / translated, "
        "%d en version originale / originals. Latence / Latency: %s ms. Transcript: %s",
        result.metrics.segments_seen,
        result.metrics.translations_seen,
        result.metrics.originals_seen,
        f"{result.metrics.first_segment_to_translation_ms:.1f}"
        if result.metrics.first_segment_to_translation_ms is not None
        else "n/a",
        result.transcript_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
