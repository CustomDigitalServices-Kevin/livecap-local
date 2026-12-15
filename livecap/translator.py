"""Ollama translation client for LiveCap Local.

Reuses the POC pattern validated in livecap-poc/bench_translate.py: model
qwen3:4b-instruct via the Ollama HTTP API (urllib stdlib, no third-party HTTP
client), temperature 0, num_predict 128, "subtitle translator" system prompt.
See CONTRACT.md for the TranscriptSegment / TranslatedSegment / queue shapes
this module reads from segment_q and writes to ui_q -- imported from
livecap.contract, never redefined here.

Direction: config.yaml only exposes a single target_lang (see
livecap.config.LiveCapConfig). Each TranscriptSegment already carries its own
detected source language (segment.lang, "fr" or "en"), so the direction is
segment.lang -> target_lang. When segment.lang == target_lang the speaker is
already talking in the target language: no Ollama call is made and the
segment is published with text="" (same convention as a failed/timed-out
translation -- overlay.py falls back to showing the VO line alone either
way).

Live-only coalescence policy: segment_q only ever carries final=True segments per
CONTRACT.md (segmenter.py never lets unstable partials cross this queue), so
there is no partial-vs-final filtering to do here. What this module DOES do
is protect against Ollama falling behind a fast talker: after taking one
segment off segment_q, it drains every segment already queued behind it
non-blockingly. Only the single most recent of that backlog is sent to
Ollama; every older segment in the backlog is still published to ui_q
immediately with text="" (VO-only fallback, latency_ms=0.0) so the
transcript/history is never silently dropped -- only its translation is
skipped while the translator is catching up. This keeps ui_q (and the
overlay) from lagging the live conversation, at the cost of not translating
every single segment during a backlog.

Ollama availability: check_ollama_health() hits GET /api/tags. TranslatorThread
calls ensure_ollama_running() before capture; if Ollama is unreachable
it tries a detached `ollama serve` subprocess and polls for a short window
before switching to transcription only. Once
running, per-segment failures/timeouts never raise out of the thread -- they
fall back to VO-only publication (see _translate_and_publish).
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Sequence

from livecap.contract import PipelineThread, TranscriptSegment, TranslatedSegment

logger = logging.getLogger(__name__)

# 127.0.0.1 and NOT "localhost": Ollama "binds 127.0.0.1 port 11434 by
# default" (https://docs.ollama.com/faq), i.e. IPv4 only, while Windows
# resolves "localhost" to ::1 first (the hosts file ships its localhost
# entries commented out, so resolution goes through the DNS client, which
# returns AF_INET6 ahead of AF_INET). urllib then spends ~2.0 s on the
# doomed ::1 connection before falling back to IPv4 -- measured 2038 ms of
# connect() for "localhost" vs 14 ms for "127.0.0.1" on this machine, which
# is paid on EVERY translation because urllib opens a fresh connection per
# call. Keep the literal IPv4 address.
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_HOST}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_HOST}/api/tags"
MODEL = "qwen3:4b-instruct"
TRANSCRIPTION_ONLY_MESSAGE = (
    "Ollama indisponible. Transcription seule. / Ollama unavailable. Transcription only."
)

#: Models offered in the overlay's settings panel, fastest first.
#:
#: Measured on the dev machine (RTX 5080, 16.3 GB) on 2026-07-20, median
#: over 5 segments:
#:   qwen3:4b-instruct   126 ms, fully on GPU even with Kyutai loaded
#:   qwen3:14b-q4_K_M    199 ms alone, but 351 ms once Kyutai holds its
#:                       ~3 GB: Ollama reports 11%/89% CPU/GPU and VRAM sits
#:                       at 15.3/16.3 GB. Still inside the 500 ms budget,
#:                       with no headroom left for another GPU consumer.
#: The 14B is the better translator (it resolves pronouns the 4B garbles)
#: but that VRAM pressure is why it is NOT the default.
MODEL_CHOICES = (
    (
        "qwen3:4b-instruct",
        "4B rapide / fast",
        "~126 ms. Par défaut / Default.",
    ),
    (
        "qwen3:14b-q4_K_M",
        "14B précis / precise",
        "~351 ms, 94 % VRAM. Meilleurs pronoms / Better pronoun handling.",
    ),
)

#: Upper bound for the settings panel, and the cap TranslatorThread keeps in
#: memory. Three previous sentences is what the context-aware MT literature
#: reports as the useful range (https://arxiv.org/pdf/1905.05979).
MAX_CONTEXT_TURNS = 5

TRANSLATE_TIMEOUT_S = 5.0
HEALTH_CHECK_TIMEOUT_S = 2.0
AUTOSTART_POLL_INTERVAL_S = 1.0
AUTOSTART_POLL_ATTEMPTS = 10  # ~10 s to let a freshly spawned `ollama serve` come up
DEFAULT_POLL_TIMEOUT_S = 0.5  # how often the thread checks its stop flag

# Maps the config.yaml target_lang code to the natural-language name Ollama
# expects in the "translate to <language>" instruction (matches the POC).
_TARGET_LANG_NAMES = {"fr": "French", "en": "English"}


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable and the auto-start attempt failed."""


class RemoteOllamaError(ValueError):
    """The selected endpoint or model would send text off this machine."""


def _model_key(model: str) -> str:
    name = model.strip().lower().removesuffix(":latest")
    return name.removeprefix("registry.ollama.ai/").removeprefix("library/")


def validate_model(model: str, remote_models: frozenset[str] = frozenset()) -> None:
    name = _model_key(model)
    if not name:
        raise ValueError("Modèle vide / Empty model")
    if name.endswith((":cloud", "-cloud")) or name in remote_models:
        raise RemoteOllamaError(
            f"Modèle Ollama distant refusé / Blocked remote Ollama model: {model}"
        )


def _require_local(url: str) -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        if (
            parsed.scheme in ("http", "https")
            and parsed.username is None
            and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
        ):
            return
    except ValueError:
        pass
    raise RemoteOllamaError("Adresse Ollama distante refusée / Blocked remote Ollama address")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_local_http = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _remote_models(tags_url: str) -> frozenset[str]:
    _require_local(tags_url)
    with _local_http.open(tags_url, timeout=HEALTH_CHECK_TIMEOUT_S) as resp:
        models = json.loads(resp.read())["models"]
    if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
        raise ValueError("Réponse Ollama invalide / Invalid Ollama response")
    return frozenset(
        _model_key(name)
        for entry in models
        if "remote_model" in entry or "remote_host" in entry
        for name in (entry.get("name"), entry.get("model"))
        if isinstance(name, str)
    )


def check_ollama_health(
    tags_url: str = OLLAMA_TAGS_URL, timeout: float = HEALTH_CHECK_TIMEOUT_S
) -> bool:
    """Return True if the Ollama HTTP API answers 200 at tags_url within timeout."""
    _require_local(tags_url)
    try:
        with _local_http.open(tags_url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException):
        return False


def ensure_ollama_running(
    tags_url: str = OLLAMA_TAGS_URL,
    poll_interval: float = AUTOSTART_POLL_INTERVAL_S,
    max_attempts: int = AUTOSTART_POLL_ATTEMPTS,
    model: str = MODEL,
) -> None:
    """Verify Ollama answers; if not, try `ollama serve` detached, then poll.

    No-op if Ollama already answers at tags_url. Raises OllamaUnavailableError
    with an actionable message if Ollama is still unreachable after the
    auto-start attempt (either because `ollama` isn't on PATH, or because it
    didn't come up within poll_interval * max_attempts seconds).
    """
    _check_model.cache_clear()
    try:
        _check_model(tags_url, model)
        return
    except OSError:
        pass

    logger.warning(
        "Ollama injoignable, démarrage automatique / Ollama unreachable, starting it (%s)",
        tags_url,
    )
    try:
        creationflags = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            if sys.platform == "win32"
            else 0
        )
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except (FileNotFoundError, OSError) as exc:
        raise OllamaUnavailableError(
            f"Ollama introuvable sur {tags_url} et impossible de lancer "
            f"'ollama serve' automatiquement ({exc}). Installez ou démarrez Ollama "
            "(https://ollama.com). LiveCap réessaiera automatiquement. / "
            "Automatic startup failed. Install or start Ollama. LiveCap will retry automatically."
        ) from exc

    for _ in range(max_attempts):
        time.sleep(poll_interval)
        try:
            _check_model(tags_url, model)
        except OSError:
            continue
        logger.info("Ollama démarré / Ollama started (%s)", tags_url)
        return

    raise OllamaUnavailableError(
        f"Ollama ne répond toujours pas sur {tags_url} après "
        f"{max_attempts * poll_interval:.0f} s. Vérifiez l'installation et le modèle. "
        "LiveCap réessaiera automatiquement. / Ollama is still unavailable. "
        "Check the installation and model. LiveCap will retry automatically. "
        f"(https://ollama.com, `ollama pull {model}`)"
    )


@lru_cache(maxsize=1)
def _check_model(tags_url: str, model: str) -> None:
    """Reuse only the last successful check for this server and model."""
    validate_model(model)
    validate_model(model, _remote_models(tags_url))


def translate_text(
    text: str,
    target_lang: str,
    chat_url: str = OLLAMA_CHAT_URL,
    model: str = MODEL,
    timeout: float = TRANSLATE_TIMEOUT_S,
    history: "Sequence[tuple[str, str]]" = (),
) -> str:
    """Call Ollama /api/chat once and return the translated text.

    temperature 0, num_predict 128, "subtitle translator" system prompt,
    stream=False -- the settings validated in livecap-poc/bench_translate.py.

    `history` carries the already-translated previous turns as
    (source_text, translation) pairs. They are replayed as real user/assistant
    messages, the "dialogue history" format: measured on 2026-07-20 it is what
    lets the model resolve polysemy ("board summary" -> "resume du conseil"
    instead of "du tableau") and it keeps terminology consistent with what is
    already on screen. Cost is negligible (40 -> ~110 prompt tokens, +1 to
    +10 ms) because generation, not prompt eval, is the bottleneck.

    IMPORTANT: the translations passed in `history` must keep their accents.
    Feeding unaccented French back to the model makes it mimic that style and
    answer "Veuillez preparer le resume" (observed 2026-07-20).

    Raises urllib.error.URLError/TimeoutError/OSError on network failure,
    json.JSONDecodeError/KeyError on a malformed response body -- callers
    (TranslatorThread) are responsible for the VO-only fallback.
    """
    _require_local(chat_url)
    _check_model(urllib.parse.urljoin(chat_url, "/api/tags"), model)
    target_name = _TARGET_LANG_NAMES[target_lang]
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"You are a subtitle translator. Translate the user message "
                f"to {target_name}. Output ONLY the translation, nothing else."
            ),
        }
    ]
    for source_text, translation in history:
        messages.append({"role": "user", "content": source_text})
        messages.append({"role": "assistant", "content": translation})
    messages.append({"role": "user", "content": text})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Sent unconditionally: qwen3:14b-q4_K_M is a thinking model and would
        # otherwise spend all 128 allowed tokens in message.thinking, returning
        # an EMPTY message.content with done_reason "length"
        # (https://docs.ollama.com/capabilities/thinking). Verified harmless on
        # the non-thinking qwen3:4b-instruct, so switching models stays safe.
        "think": False,
        "options": {"temperature": 0, "num_predict": 128},
    }
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _local_http.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body["message"]["content"].strip()


class TranslatorThread(PipelineThread):
    """Consumes segment_q, produces TranslatedSegment onto ui_q.

    See the module docstring for the direction/coalescence/fallback policy.
    Call stop() then join() for a clean shutdown -- the run loop polls
    segment_q with a short timeout so it notices the stop flag promptly
    instead of blocking forever on an empty queue.
    """

    def __init__(
        self,
        segment_q: "queue.Queue[TranscriptSegment]",
        ui_q: "queue.Queue[TranslatedSegment]",
        target_lang: str,
        chat_url: str = OLLAMA_CHAT_URL,
        tags_url: str = OLLAMA_TAGS_URL,
        model: str = MODEL,
        translate_timeout: float = TRANSLATE_TIMEOUT_S,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT_S,
        context_turns: int = 0,
        live: bool = True,
    ) -> None:
        if target_lang not in _TARGET_LANG_NAMES:
            raise ValueError(
                f"target_lang={target_lang!r} invalide, attendu 'fr' ou 'en'"
            )
        super().__init__(target=self._work, name="TranslatorThread", daemon=True)
        _require_local(chat_url)
        _require_local(tags_url)
        validate_model(model)
        self._live = live
        self._finished = threading.Event()
        self._prepared = False
        self.transcription_only = False
        self._segment_q = segment_q
        self._ui_q = ui_q
        self._chat_url = chat_url if chat_url != OLLAMA_CHAT_URL else urllib.parse.urljoin(
            tags_url, "/api/chat"
        )
        self._tags_url = tags_url if tags_url != OLLAMA_TAGS_URL else urllib.parse.urljoin(
            chat_url, "/api/tags"
        )
        self._translate_timeout = translate_timeout
        self._poll_timeout = poll_timeout
        self._stop_event = threading.Event()

        # Live-tunable settings (overlay settings panel writes them from the
        # Qt thread while run() reads them here). Guarded by _settings_lock:
        # each of these is read once per segment into a local, so a change
        # mid-translation takes effect on the NEXT segment rather than
        # tearing a call in half.
        self._settings_lock = threading.Lock()
        self._version = 0
        self._target_lang = target_lang
        self._model = model
        self._context_turns = max(0, min(context_turns, MAX_CONTEXT_TURNS))
        # (source_text, translation) of the last successfully translated
        # segments, oldest first. Protected by _settings_lock.
        self._history: list[tuple[str, str]] = []

    def stop(self) -> None:
        self._stop_event.set()

    def finish(self) -> None:
        """The producer has exited. Drain all remaining requests."""
        self._finished.set()

    def prepare(self) -> None:
        if self._prepared:
            return
        host = os.environ.get("OLLAMA_HOST")
        if host:
            url = host if "://" in host else f"http://{host}"
            parsed = urllib.parse.urlsplit(url)
            if parsed.hostname in ("0.0.0.0", "::") and parsed.scheme == "http":
                if self._tags_url == OLLAMA_TAGS_URL:
                    base = f"http://127.0.0.1:{parsed.port or 11434}"
                    self._tags_url = f"{base}/api/tags"
                    self._chat_url = f"{base}/api/chat"
            else:
                _require_local(url)
        self._prepare_model(self.model)
        self._prepared = True

    def _prepare_model(self, model: str) -> None:
        try:
            if not self._prepared:
                ensure_ollama_running(tags_url=self._tags_url, model=model)
            else:
                _check_model(self._tags_url, model)
        except RemoteOllamaError:
            raise
        except (
            OllamaUnavailableError, http.client.HTTPException, OSError, ValueError, KeyError, TypeError,
        ) as exc:
            self._announce_transcription_only(exc)

    def _announce_transcription_only(self, exc: Exception) -> None:
        self.transcription_only = True
        if logger.isEnabledFor(logging.WARNING):
            logger.warning("%s (%s)", TRANSCRIPTION_ONLY_MESSAGE, exc)
        else:
            print(f"{TRANSCRIPTION_ONLY_MESSAGE} ({exc})", file=sys.stderr, flush=True)

    # --- live settings (safe to call from the Qt thread) -------------------

    @property
    def target_lang(self) -> str:
        with self._settings_lock:
            return self._target_lang

    def set_target_lang(self, target_lang: str) -> None:
        if target_lang not in _TARGET_LANG_NAMES:
            raise ValueError(
                f"target_lang={target_lang!r} invalide, attendu 'fr' ou 'en'"
            )
        with self._settings_lock:
            if target_lang == self._target_lang:
                return
            self._target_lang = target_lang
            self._version += 1
            self._history.clear()
        logger.info("Langue cible -> %s", target_lang)

    @property
    def model(self) -> str:
        with self._settings_lock:
            return self._model

    def set_model(self, model: str) -> None:
        validate_model(model)
        if self._prepared and model != self.model:
            self._prepare_model(model)
        with self._settings_lock:
            if model == self._model:
                return
            self._model = model
            self._version += 1
            self._history.clear()
        logger.info("Modele de traduction -> %s", model)

    @property
    def context_turns(self) -> int:
        with self._settings_lock:
            return self._context_turns

    def set_context_turns(self, turns: int) -> None:
        clamped = max(0, min(int(turns), MAX_CONTEXT_TURNS))
        with self._settings_lock:
            self._context_turns = clamped
        logger.info("Tours de contexte -> %d", clamped)

    def clear_context(self) -> None:
        """Drop the accumulated dialogue history (new topic, language switch)."""
        with self._settings_lock:
            self._history.clear()

    def _work(self) -> None:
        self.prepare()
        while not self._stop_event.is_set():
            if self._finished.is_set() and self._segment_q.empty():
                return
            try:
                segment = self._segment_q.get(timeout=self._poll_timeout)
            except queue.Empty:
                continue
            if self._live:
                segment = self._drain_backlog_keep_latest(segment)
            self._translate_and_publish(segment)

    def _drain_backlog_keep_latest(
        self, segment: TranscriptSegment
    ) -> TranscriptSegment:
        """Non-blockingly collapse any backlog down to the most recent segment.

        Every segment discarded this way is still published to ui_q with an
        empty translation (VO-only fallback) so the transcript is not lost --
        only its translation is skipped under load. See module docstring.
        """
        latest = segment
        while True:
            try:
                next_segment = self._segment_q.get_nowait()
            except queue.Empty:
                break
            self._publish(latest, text="", latency_ms=0.0)
            latest = next_segment
        return latest

    def _translate_and_publish(self, segment: TranscriptSegment) -> None:
        # Snapshot the live settings once, so one segment is translated with
        # one coherent configuration even if the panel changes mid-call.
        with self._settings_lock:
            target_lang = self._target_lang
            model = self._model
            context_turns = self._context_turns
            version = self._version
            history = tuple(self._history[-context_turns:]) if context_turns else ()

        if segment.lang == target_lang:
            # No translation requested or available for this segment.
            self._publish(segment, text="", latency_ms=0.0)
            return
        t0 = time.perf_counter()
        try:
            translation = translate_text(
                segment.text,
                target_lang,
                chat_url=self._chat_url,
                model=model,
                timeout=self._translate_timeout,
                history=history,
            )
        except RemoteOllamaError:
            raise
        except (
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            self._announce_transcription_only(exc)
            self._publish(segment, text="", latency_ms=0.0)
            return
        self.transcription_only = False
        latency_ms = (time.perf_counter() - t0) * 1000 if translation else 0.0
        with self._settings_lock:
            if translation and self._version == version:
                self._history.append((segment.text, translation))
                del self._history[:-MAX_CONTEXT_TURNS]
        self._publish(segment, text=translation, latency_ms=latency_ms)

    def _publish(
        self, segment: TranscriptSegment, *, text: str, latency_ms: float
    ) -> None:
        translated = TranslatedSegment(source=segment, text=text, latency_ms=latency_ms)
        while True:
            try:
                self._ui_q.put(translated, timeout=self._poll_timeout)
                return
            except queue.Full:
                if self._stop_event.is_set():
                    return
