"""Tests for livecap.translator: nominal, timeout, coalescence, health/autostart.

Uses a local mock Ollama HTTP server (http.server.ThreadingHTTPServer on an
OS-assigned port) that fakes /api/tags, /api/generate and /api/chat -- no dependency on a
real Ollama install for these unit tests. The one exception is
test_translate_text_live_ollama_latency, which talks to a REAL local Ollama
instance if one is reachable (skipped otherwise) to satisfy the PRD's
"latence mediane < 500 ms" acceptance criterion end to end.
"""

from __future__ import annotations

import json
import threading
import time
import unittest.mock
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterator

import pytest

from livecap.contract import TranscriptSegment, make_segment_queue, make_ui_queue
from livecap.translator import (
    MAX_CONTEXT_TURNS,
    OllamaUnavailableError,
    TranslatorThread,
    check_ollama_health,
    ensure_ollama_running,
    translate_text,
)


class _MockOllamaServer(ThreadingHTTPServer):
    """Minimal fake of the Ollama endpoints this module calls.

    Behavior is driven by plain attributes set by each test:
        tags_up: bool -- whether GET /api/tags answers 200 or is refused.
        chat_delay_s: float -- sleep before answering POST /api/chat (timeout test).
        chat_response_fn: Callable[[dict], str] -- builds the "content" field.
        received_chat_requests: list[dict] -- every decoded /api/chat body received.
    """

    tags_up: bool = True
    missing_model: str | None = None
    truncated_path: str | None = None
    chat_delay_s: float = 0.0
    chat_response_fn: Callable[[dict], str] = staticmethod(
        lambda body: "mock translation"
    )
    received_chat_requests: list

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.received_chat_requests = []
        self.tag_requests = 0
        self.load_requests = []
        self.models = []

    def handle_error(self, request: object, client_address: object) -> None:
        # A client that already timed out (test_translator_thread_timeout_*)
        # closes its socket before this server finishes sleeping and writing
        # the delayed response; that BrokenPipeError/ConnectionResetError is
        # expected in that test and not a real server bug, so stay quiet.
        pass


class _MockOllamaHandler(BaseHTTPRequestHandler):
    server: _MockOllamaServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass  # silence default request logging during tests

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self.server.tag_requests += 1
            if self.path == self.server.truncated_path:
                self._reply_truncated()
            elif self.server.tags_up:
                self._reply_json(200, {"models": self.server.models})
            else:
                self.send_error(503)
        else:
            self.send_error(404)

    def _reply_truncated(self):
        self.send_response(200)
        self.send_header("Content-Length", "13")
        self.end_headers()
        self.wfile.write(b'{"done":')
        self.close_connection = True

    def do_POST(self) -> None:
        if self.path not in ("/api/chat", "/api/generate"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        if self.path == self.server.truncated_path:
            self._reply_truncated()
            return
        if self.path == "/api/generate":
            self.server.load_requests.append(body)
            self.send_error(404)
            return
        self.server.received_chat_requests.append(body)
        if body["model"] == self.server.missing_model:
            self.send_error(404)
            return
        if self.server.chat_delay_s:
            time.sleep(self.server.chat_delay_s)
        content = self.server.chat_response_fn(body)
        self._reply_json(
            200,
            {
                "message": {"content": content},
                "eval_count": 5,
                "eval_duration": 50_000_000,
            },
        )

    def _reply_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def ollama_mock() -> Iterator[_MockOllamaServer]:
    server = _MockOllamaServer(("127.0.0.1", 0), _MockOllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    server.chat_url = f"http://{host}:{port}/api/chat"  # type: ignore[attr-defined]
    server.tags_url = f"http://{host}:{port}/api/tags"  # type: ignore[attr-defined]
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _segment(text: str, lang: str) -> TranscriptSegment:
    return TranscriptSegment(text=text, lang=lang, t_start=0.0, t_end=1.0, final=True)


# --- translate_text (direct HTTP call) --------------------------------------


def test_translate_text_nominal(ollama_mock: _MockOllamaServer) -> None:
    ollama_mock.chat_response_fn = lambda body: "Bonjour le monde"
    result = translate_text("Hello world", "fr", chat_url=ollama_mock.chat_url)  # type: ignore[attr-defined]
    assert result == "Bonjour le monde"
    assert ollama_mock.received_chat_requests[0]["model"] == "qwen3:4b-instruct"
    assert ollama_mock.received_chat_requests[0]["options"] == {
        "temperature": 0,
        "num_predict": 128,
    }


def test_translate_text_raises_on_timeout(ollama_mock: _MockOllamaServer) -> None:
    ollama_mock.chat_delay_s = 0.3
    with pytest.raises((TimeoutError, OSError)):
        translate_text("Hello", "fr", chat_url=ollama_mock.chat_url, timeout=0.05)  # type: ignore[attr-defined]


# --- TranslatorThread: nominal / timeout fallback / same-language skip ------


def test_translator_thread_translates_and_publishes(
    ollama_mock: _MockOllamaServer,
) -> None:
    ollama_mock.chat_response_fn = lambda body: "Bonjour le monde"
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="fr",
        chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
        poll_timeout=0.05,
    )
    thread.start()
    try:
        seg = _segment("Hello world", "en")
        segment_q.put(seg)
        translated = ui_q.get(timeout=3)
        assert translated.source is seg
        assert translated.text == "Bonjour le monde"
        assert translated.latency_ms > 0
    finally:
        thread.stop()
        thread.join(timeout=2)


def test_translator_thread_timeout_falls_back_to_vo(
    ollama_mock: _MockOllamaServer,
) -> None:
    ollama_mock.chat_delay_s = 0.5
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="en",
        chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
        translate_timeout=0.1,
        poll_timeout=0.05,
    )
    thread.start()
    try:
        seg = _segment("Bonjour", "fr")
        segment_q.put(seg)
        translated = ui_q.get(timeout=3)
        assert translated.source is seg
        assert translated.text == ""
        assert translated.latency_ms == 0.0
    finally:
        thread.stop()
        thread.join(timeout=2)


def test_translator_thread_skips_translation_when_language_matches(
    ollama_mock: _MockOllamaServer,
) -> None:
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="fr",
        chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
        poll_timeout=0.05,
    )
    thread.start()
    try:
        seg = _segment("Bonjour", "fr")
        segment_q.put(seg)
        translated = ui_q.get(timeout=3)
        assert translated.text == ""
        assert translated.latency_ms == 0.0
    finally:
        thread.stop()
        thread.join(timeout=2)
    assert ollama_mock.received_chat_requests == []


def test_translator_thread_rejects_invalid_target_lang(
    ollama_mock: _MockOllamaServer,
) -> None:
    with pytest.raises(ValueError, match="target_lang"):
        TranslatorThread(
            make_segment_queue(),
            make_ui_queue(),
            target_lang="de",
            chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
            tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
        )


# --- Coalescence: tested against the private method directly ---------------
#
# A real threaded test racing segment_q.put() against the thread's own
# get()/get_nowait() loop would be timing-dependent and flaky. The
# coalescence behavior is fully captured by _drain_backlog_keep_latest, so it
# is exercised directly and deterministically here instead.


def test_drain_backlog_keeps_latest_and_publishes_fallback_for_rest(
    ollama_mock: _MockOllamaServer,
) -> None:
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="fr",
        chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
    )
    seg1 = _segment("one", "en")
    seg2 = _segment("two", "en")
    seg3 = _segment("three", "en")
    segment_q.put(seg2)
    segment_q.put(seg3)

    latest = thread._drain_backlog_keep_latest(seg1)

    assert latest is seg3
    first = ui_q.get_nowait()
    second = ui_q.get_nowait()
    assert first.source is seg1
    assert first.text == ""
    assert second.source is seg2
    assert second.text == ""
    assert ui_q.empty()


def test_drain_backlog_noop_when_queue_empty(ollama_mock: _MockOllamaServer) -> None:
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="fr",
        chat_url=ollama_mock.chat_url,  # type: ignore[attr-defined]
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
    )
    seg = _segment("solo", "en")
    latest = thread._drain_backlog_keep_latest(seg)
    assert latest is seg
    assert ui_q.empty()


# --- Health check / auto-start ------------------------------------------


def test_check_ollama_health_true_when_reachable(
    ollama_mock: _MockOllamaServer,
) -> None:
    assert check_ollama_health(ollama_mock.tags_url) is True  # type: ignore[attr-defined]


def test_check_ollama_health_false_when_unreachable() -> None:
    assert check_ollama_health("http://127.0.0.1:1/api/tags", timeout=0.2) is False


def test_ensure_ollama_running_noop_when_already_up(
    ollama_mock: _MockOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_popen(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Popen should not be called when Ollama is already healthy"
        )

    monkeypatch.setattr("livecap.translator.subprocess.Popen", _fail_popen)
    ensure_ollama_running(tags_url=ollama_mock.tags_url)  # type: ignore[attr-defined]


def test_ensure_ollama_running_raises_when_ollama_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing_popen(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("ollama not on PATH")

    monkeypatch.setattr("livecap.translator.subprocess.Popen", _missing_popen)
    with pytest.raises(OllamaUnavailableError, match="introuvable") as error:
        ensure_ollama_running(
            tags_url="http://127.0.0.1:1/api/tags", poll_interval=0.01, max_attempts=1
        )
    assert "Install or start Ollama" in str(error.value)
    assert "retry automatically" in str(error.value)


def test_ensure_ollama_running_recovers_after_autostart(
    ollama_mock: _MockOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama_mock.tags_up = False

    def _fake_popen(*args: object, **kwargs: object) -> unittest.mock.Mock:
        def _bring_up() -> None:
            time.sleep(0.05)
            ollama_mock.tags_up = True

        threading.Thread(target=_bring_up, daemon=True).start()
        return unittest.mock.Mock()

    monkeypatch.setattr("livecap.translator.subprocess.Popen", _fake_popen)
    ensure_ollama_running(
        tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
        poll_interval=0.02,
        max_attempts=20,
    )
    assert ollama_mock.tags_up is True


def test_ensure_ollama_running_raises_after_exhausting_attempts(
    ollama_mock: _MockOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama_mock.tags_up = False
    monkeypatch.setattr(
        "livecap.translator.subprocess.Popen", lambda *a, **k: unittest.mock.Mock()
    )
    with pytest.raises(OllamaUnavailableError, match="ne répond toujours pas") as error:
        ensure_ollama_running(
            tags_url=ollama_mock.tags_url,  # type: ignore[attr-defined]
            poll_interval=0.01,
            max_attempts=2,
        )
    assert "Check the installation" in str(error.value)
    assert "retry automatically" in str(error.value)


@pytest.mark.parametrize("bind", ["http://0.0.0.0:{port}/", "[::]:{port}", "http://[::]:{port}/"])
def test_wildcard_host_uses_loopback_on_configured_port(ollama_mock, monkeypatch, bind):
    monkeypatch.setenv("OLLAMA_HOST", bind.format(port=ollama_mock.server_port))
    output = make_ui_queue()
    thread = TranslatorThread(make_segment_queue(), output, "fr")
    thread.prepare()
    assert thread._tags_url == ollama_mock.tags_url
    assert thread._chat_url == ollama_mock.chat_url
    thread._translate_and_publish(_segment("Hello.", "en"))
    assert output.get_nowait().text == "mock translation"


def test_wildcard_host_starts_stopped_ollama(ollama_mock, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    ollama_mock.tags_up = False

    def start_server(command, **kwargs):
        assert command == ["ollama", "serve"]
        ollama_mock.tags_up = True
        return unittest.mock.Mock()

    monkeypatch.setattr("livecap.translator.subprocess.Popen", start_server)
    thread = TranslatorThread(
        make_segment_queue(), make_ui_queue(), "fr",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    assert ollama_mock.tags_up
    assert not thread.transcription_only
    thread._translate_and_publish(_segment("Hello.", "en"))
    assert ollama_mock.received_chat_requests[0]["model"] == thread.model


def test_ollama_recovery_retries_on_next_eligible_segment(ollama_mock, monkeypatch, caplog):
    ollama_mock.tags_up = False
    monkeypatch.setattr(
        "livecap.translator.subprocess.Popen", unittest.mock.Mock(side_effect=FileNotFoundError)
    )
    output = make_ui_queue()
    thread = TranslatorThread(
        make_segment_queue(), output, "fr",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    assert thread.transcription_only
    assert "Transcription seule" in caplog.text
    thread._translate_and_publish(_segment("First.", "en"))
    assert output.get_nowait().text == ""
    ollama_mock.tags_up = True
    thread._translate_and_publish(_segment("Second.", "en"))
    assert output.get_nowait().text == "mock translation"
    assert not thread.transcription_only
    assert not ollama_mock.load_requests


def test_tags_checked_on_model_change_not_per_sentence(ollama_mock):
    output = make_ui_queue()
    thread = TranslatorThread(
        make_segment_queue(), output, "fr",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    checks = ollama_mock.tag_requests
    assert checks == 1
    ollama_mock.tags_up = False
    for text in ("First.", "Second."):
        thread._translate_and_publish(_segment(text, "en"))
        assert output.get_nowait().text == "mock translation"
    assert ollama_mock.tag_requests == checks
    ollama_mock.tags_up = True
    ollama_mock.models = [{"name": "alias", "remote_model": "remote"}]
    with pytest.raises(ValueError, match="distant.*remote"):
        thread.set_model("alias")
    assert ollama_mock.tag_requests == checks + 1
    ollama_mock.models = [{"name": thread.model, "remote_host": "remote"}]
    with pytest.raises(ValueError, match="distant.*remote"):
        translate_text("Third.", "fr", chat_url=ollama_mock.chat_url.replace("127.0.0.1", "localhost"))
    assert ollama_mock.tag_requests == checks + 2
    assert len(ollama_mock.received_chat_requests) == 2


def test_unavailable_ollama_recommends_selected_model(ollama_mock, caplog, monkeypatch):
    ollama_mock.tags_up = False
    monkeypatch.setattr("livecap.translator.subprocess.Popen", unittest.mock.Mock())
    monkeypatch.setattr(
        "livecap.translator.ensure_ollama_running",
        partial(ensure_ollama_running, poll_interval=0.01, max_attempts=1),
    )
    thread = TranslatorThread(
        make_segment_queue(), make_ui_queue(), "fr", model="qwen3:14b-q4_K_M",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    assert "ollama pull qwen3:14b-q4_K_M" in caplog.text
    assert "ollama pull qwen3:4b-instruct" not in caplog.text


@pytest.mark.parametrize("endpoint", ["/api/tags", "/api/chat"])
def test_truncated_http_response_preserves_original(ollama_mock, caplog, endpoint):
    ollama_mock.truncated_path = endpoint
    output = make_ui_queue()
    thread = TranslatorThread(
        make_segment_queue(), output, "fr",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    if endpoint == "/api/tags":
        assert thread.transcription_only
        assert "Transcription seule" in caplog.text
        assert "Transcription only" in caplog.text
    segment = _segment("Hello.", "en")
    thread._translate_and_publish(segment)
    result = output.get_nowait()
    assert result.source == segment
    assert result.text == ""
    assert thread.transcription_only
    assert "Transcription seule" in caplog.text
    assert "Transcription only" in caplog.text


def test_model_change_retries_after_missing_model(ollama_mock):
    segments, output = make_segment_queue(), make_ui_queue()
    thread = TranslatorThread(
        segments, output, "fr", model="qwen3:14b-q4_K_M", poll_timeout=0.02,
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    ollama_mock.missing_model = "qwen3:14b-q4_K_M"
    ollama_mock.models = [{"name": "qwen3:4b-instruct"}]
    thread.prepare()
    thread.start()
    try:
        segments.put(_segment("First.", "en"))
        assert output.get(timeout=2).text == ""
        assert thread.transcription_only
        thread.set_model("qwen3:4b-instruct")
        segments.put(_segment("Second.", "en"))
        assert output.get(timeout=2).text == "mock translation"
        assert not thread.transcription_only
        assert [req["model"] for req in ollama_mock.received_chat_requests] == [
            "qwen3:14b-q4_K_M", "qwen3:4b-instruct",
        ]
        assert not ollama_mock.load_requests
    finally:
        thread.stop()
        thread.join(timeout=2)


def test_prepare_validates_model_without_loading_weights(ollama_mock):
    thread = TranslatorThread(
        make_segment_queue(), make_ui_queue(), "fr", model="local:4b",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    thread.prepare()
    assert ollama_mock.tag_requests == 1
    assert not ollama_mock.load_requests
    assert not ollama_mock.received_chat_requests
    assert not thread.transcription_only


def test_invalid_model_inventory_announces_transcription_only(ollama_mock, caplog):
    ollama_mock.models = [None]
    thread = TranslatorThread(
        make_segment_queue(), make_ui_queue(), "fr",
        chat_url=ollama_mock.chat_url, tags_url=ollama_mock.tags_url,
    )
    thread.prepare()
    assert thread.transcription_only
    assert "Invalid Ollama response" in caplog.text
    assert "Transcription seule" in caplog.text
    assert not ollama_mock.received_chat_requests


# --- Live integration (real Ollama) -----------------------------------------


@pytest.mark.skipif(
    not check_ollama_health(), reason="Ollama non demarre localement sur :11434"
)
def test_translate_text_live_ollama_latency() -> None:
    """PRD acceptance: latence mediane < 500 ms pour la traduction (POC 2026-07-18)."""
    # The first chat request loads the model and is excluded from the median.
    assert translate_text("Hello, this is a warmup.", "fr")
    segments = [
        "Good morning everyone, thank you for joining this meeting.",
        "Can you confirm the data migration schedule before the end of the month?",
        "Let's move on to the next agenda item.",
    ]
    latencies_ms = []
    for text in segments:
        t0 = time.perf_counter()
        result = translate_text(text, "fr")
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        assert result  # non-empty translation
    median_ms = sorted(latencies_ms)[len(latencies_ms) // 2]
    assert median_ms < 500, f"latence mediane {median_ms:.0f} ms >= 500 ms"


def test_ollama_host_is_a_literal_ipv4_address() -> None:
    """Regression guard for the 2026-07-20 latency bug.

    Ollama binds 127.0.0.1 only (https://docs.ollama.com/faq). On Windows
    "localhost" resolves to ::1 before 127.0.0.1, and urllib burns ~2.0 s on
    that dead IPv6 attempt before falling back -- on EVERY call, since it
    opens a fresh connection per request. Measured on the dev machine:
    2038 ms connect() via "localhost" vs 14 ms via "127.0.0.1", which pushed
    the median translation from 124 ms to 2226 ms and blew the 500 ms budget.
    Any hostname that can resolve to IPv6 first must not come back here.
    """
    from urllib.parse import urlparse

    from livecap.translator import OLLAMA_CHAT_URL, OLLAMA_HOST, OLLAMA_TAGS_URL

    for url in (OLLAMA_HOST, OLLAMA_CHAT_URL, OLLAMA_TAGS_URL):
        host = urlparse(url).hostname
        assert host == "127.0.0.1", (
            f"{url!r} doit viser 127.0.0.1 en litteral, pas {host!r} "
            "(voir le commentaire de OLLAMA_HOST dans livecap/translator.py)"
        )


# --- contexte de dialogue et reglages a chaud (panneau roue dentee) --------


def test_translate_text_sends_think_false(ollama_mock: _MockOllamaServer) -> None:
    """think=False protege les modeles thinking (14B) d'un content vide."""
    translate_text(
        "Hello", "fr", chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat"
    )
    assert ollama_mock.received_chat_requests[-1]["think"] is False


def test_translate_text_replays_history_as_dialogue_turns(
    ollama_mock: _MockOllamaServer,
) -> None:
    """L'historique part en vrais tours user/assistant, dans l'ordre."""
    translate_text(
        "Can you check the flows again?",
        "fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
        history=[
            ("Let's review the flows.", "Passons en revue les flux."),
            ("Three of them fail.", "Trois d'entre eux echouent."),
        ],
    )
    messages = ollama_mock.received_chat_requests[-1]["messages"]
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == "Let's review the flows."
    assert messages[2]["content"] == "Passons en revue les flux."
    # Le segment a traduire reste le DERNIER message.
    assert messages[-1]["content"] == "Can you check the flows again?"


def test_translate_text_without_history_keeps_two_messages(
    ollama_mock: _MockOllamaServer,
) -> None:
    translate_text(
        "Hello", "fr", chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat"
    )
    messages = ollama_mock.received_chat_requests[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]


def test_thread_setters_are_reflected(ollama_mock: _MockOllamaServer) -> None:
    thread = TranslatorThread(
        make_segment_queue(),
        make_ui_queue(),
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
    )
    thread.set_model("qwen3:14b-q4_K_M")
    thread.set_context_turns(3)
    thread.set_target_lang("en")

    assert thread.model == "qwen3:14b-q4_K_M"
    assert thread.context_turns == 3
    assert thread.target_lang == "en"


def test_thread_context_turns_is_clamped(ollama_mock: _MockOllamaServer) -> None:
    thread = TranslatorThread(
        make_segment_queue(),
        make_ui_queue(),
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
    )
    thread.set_context_turns(-5)
    assert thread.context_turns == 0
    thread.set_context_turns(999)
    assert thread.context_turns == MAX_CONTEXT_TURNS


def test_thread_rejects_invalid_target_lang(ollama_mock: _MockOllamaServer) -> None:
    thread = TranslatorThread(
        make_segment_queue(),
        make_ui_queue(),
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
    )
    with pytest.raises(ValueError):
        thread.set_target_lang("de")


def test_thread_feeds_history_into_next_translation(
    ollama_mock: _MockOllamaServer,
) -> None:
    """Avec context_turns>0, la traduction precedente est rejouee ensuite."""
    ollama_mock.chat_response_fn = staticmethod(lambda body: "traduction mock")
    segment_q = make_segment_queue()
    ui_q = make_ui_queue()
    thread = TranslatorThread(
        segment_q,
        ui_q,
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
        context_turns=2,
    )

    first = TranscriptSegment(
        text="First sentence.", lang="en", t_start=0.0, t_end=1.0, final=True
    )
    second = TranscriptSegment(
        text="Second sentence.", lang="en", t_start=1.0, t_end=2.0, final=True
    )
    thread._translate_and_publish(first)
    thread._translate_and_publish(second)

    messages = ollama_mock.received_chat_requests[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "First sentence."
    assert messages[2]["content"] == "traduction mock"
    assert messages[-1]["content"] == "Second sentence."


def test_thread_context_zero_sends_no_history(ollama_mock: _MockOllamaServer) -> None:
    segment_q = make_segment_queue()
    thread = TranslatorThread(
        segment_q,
        make_ui_queue(),
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
        context_turns=0,
    )
    for text in ("First sentence.", "Second sentence."):
        thread._translate_and_publish(
            TranscriptSegment(text=text, lang="en", t_start=0.0, t_end=1.0, final=True)
        )
    messages = ollama_mock.received_chat_requests[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]


def test_changing_target_lang_clears_history(ollama_mock: _MockOllamaServer) -> None:
    """L'historique est en langue cible: le garder ferait repondre en FR apres bascule EN."""
    thread = TranslatorThread(
        make_segment_queue(),
        make_ui_queue(),
        target_lang="fr",
        chat_url=f"http://127.0.0.1:{ollama_mock.server_port}/api/chat",
        context_turns=2,
    )
    thread._translate_and_publish(
        TranscriptSegment(
            text="Hello there.", lang="en", t_start=0.0, t_end=1.0, final=True
        )
    )
    assert thread._history

    thread.set_target_lang("en")
    assert thread._history == []


@pytest.mark.parametrize("endpoint", ["chat_url", "tags_url"])
def test_thread_rejects_remote_endpoints(endpoint):
    with pytest.raises(ValueError, match="distant.*remote"):
        TranslatorThread(make_segment_queue(), make_ui_queue(), "fr",
                         **{endpoint: "http://example.org:11434/api/chat"})


def test_transcription_only_notice_survives_error_log_level(ollama_mock, monkeypatch, caplog, capsys):
    import logging

    def missing_ollama(*args, **kwargs):
        raise FileNotFoundError("ollama")

    ollama_mock.tags_up = False
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr("livecap.translator.subprocess.Popen", missing_ollama)
    thread = TranslatorThread(make_segment_queue(), make_ui_queue(), "fr",
                              tags_url=ollama_mock.tags_url)
    with caplog.at_level(logging.ERROR):
        thread.prepare()
    assert thread.transcription_only
    notice = capsys.readouterr().err
    assert "Transcription seule" in notice
    assert "Transcription only" in notice
    assert "Install or start Ollama" in notice
    assert "retry automatically" in notice


def test_unavailable_ollama_still_publishes_original(monkeypatch, caplog):
    def missing_ollama(*args, **kwargs):
        raise FileNotFoundError("ollama")

    monkeypatch.setattr("livecap.translator.subprocess.Popen", missing_ollama)
    segments, output = make_segment_queue(), make_ui_queue()
    segment = _segment("Hello.", "en")
    segments.put(segment)
    thread = TranslatorThread(segments, output, "fr", poll_timeout=0.02,
                              tags_url="http://127.0.0.1:1/api/tags")
    thread.prepare()
    assert thread.transcription_only
    thread.start()
    try:
        result = output.get(timeout=4)
        assert result.source is segment
        assert result.text == ""
        assert "Transcription seule" in caplog.text
        assert "Transcription only" in caplog.text
    finally:
        thread.stop()
        thread.join(timeout=1)


def test_enabling_context_during_request_keeps_current_translation(ollama_mock):
    thread = TranslatorThread(make_segment_queue(), make_ui_queue(), "fr",
                              chat_url=ollama_mock.chat_url)

    def enable_history(body):
        thread.set_context_turns(1)
        return "Bonjour."

    ollama_mock.chat_response_fn = enable_history
    thread._translate_and_publish(_segment("Hello.", "en"))
    thread._translate_and_publish(_segment("Next.", "en"))
    messages = ollama_mock.received_chat_requests[-1]["messages"]
    assert messages[1:] == [
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Bonjour."},
        {"role": "user", "content": "Next."},
    ]


def test_language_change_during_request_discards_old_context(ollama_mock):
    thread = TranslatorThread(make_segment_queue(), make_ui_queue(), "fr",
                              chat_url=ollama_mock.chat_url, context_turns=2)

    def switch_language(body):
        thread.set_target_lang("en")
        return "Bonjour."

    ollama_mock.chat_response_fn = switch_language
    thread._translate_and_publish(_segment("Hello.", "en"))
    assert thread.target_lang == "en"
    thread._translate_and_publish(_segment("Merci.", "fr"))
    messages = ollama_mock.received_chat_requests[-1]["messages"]
    assert [item["role"] for item in messages] == ["system", "user"]


def test_direct_translation_rejects_remote_alias(ollama_mock):
    ollama_mock.models = [{"model": "alias:latest", "remote_host": "remote"}]
    with pytest.raises(ValueError, match="distant.*remote"):
        translate_text("Hello", "fr", chat_url=ollama_mock.chat_url, model="alias")
    assert ollama_mock.received_chat_requests == []
