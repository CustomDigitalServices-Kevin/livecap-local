"""Tests for livecap.overlay: geometry math, config application, queue
consumption/history, and pause via pytest-qt (qtbot).
"""

from __future__ import annotations

import queue

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontMetrics, QKeySequence, QShortcut

from livecap.config import OverlayConfig
from livecap.contract import TranscriptSegment, TranslatedSegment, make_ui_queue
from livecap.overlay import Overlay, compute_geometry, wrap_text

SCREEN_W = 1920
SCREEN_H = 1080


def _config(**overrides: object) -> OverlayConfig:
    base = dict(position="bottom-center", font_size=22, click_through=False, history=3)
    base.update(overrides)
    return OverlayConfig(**base)  # type: ignore[arg-type]


def _translated(text: str, translation: str, lang: str = "en") -> TranslatedSegment:
    source = TranscriptSegment(text=text, lang=lang, t_start=0.0, t_end=1.0, final=True)
    return TranslatedSegment(source=source, text=translation, latency_ms=42.0)


# --- compute_geometry (pure function, no Qt widget needed) ------------------


def test_compute_geometry_top_left() -> None:
    x, y = compute_geometry("top-left", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == (24, 24)


def test_compute_geometry_top_center() -> None:
    x, y = compute_geometry("top-center", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == ((SCREEN_W - 200) // 2, 24)


def test_compute_geometry_top_right() -> None:
    x, y = compute_geometry("top-right", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == (SCREEN_W - 24 - 200, 24)


def test_compute_geometry_bottom_left() -> None:
    x, y = compute_geometry("bottom-left", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == (24, SCREEN_H - 24 - 100)


def test_compute_geometry_bottom_center() -> None:
    x, y = compute_geometry("bottom-center", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == ((SCREEN_W - 200) // 2, SCREEN_H - 24 - 100)


def test_compute_geometry_bottom_right() -> None:
    x, y = compute_geometry("bottom-right", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    assert (x, y) == (SCREEN_W - 24 - 200, SCREEN_H - 24 - 100)


def test_compute_geometry_bottom_anchor_fixed_as_height_grows() -> None:
    """Growing height must keep the bottom edge (y + height) fixed."""
    x1, y1 = compute_geometry("bottom-center", 200, 100, SCREEN_W, SCREEN_H, margin=24)
    x2, y2 = compute_geometry("bottom-center", 200, 250, SCREEN_W, SCREEN_H, margin=24)
    assert y1 + 100 == y2 + 250


def test_compute_geometry_invalid_position_raises() -> None:
    with pytest.raises(ValueError, match="position"):
        compute_geometry("middle", 100, 100, SCREEN_W, SCREEN_H)


# --- Overlay widget: config application -------------------------------------


def test_overlay_applies_window_flags(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(click_through=False), ui_q)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.Tool
    assert not (flags & Qt.WindowType.WindowTransparentForInput)
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    overlay.shutdown()


def test_overlay_click_through_sets_transparent_for_input(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(click_through=True), ui_q)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    assert overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput
    overlay.shutdown()


# --- Overlay widget: ui_q consumption / history -----------------------------


def test_overlay_renders_segment_from_queue(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    seg = _translated("Hello world", "Bonjour le monde")
    ui_q.put(seg)

    qtbot.waitUntil(lambda: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]

    texts = [line.text for line in overlay._render_lines]
    assert "Hello world" in texts
    assert "Bonjour le monde" in texts
    overlay.shutdown()


def test_overlay_fallback_vo_only_segment_renders_single_line(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    seg = _translated("Bonjour", "")  # empty text = fallback (timeout/same-language)
    ui_q.put(seg)
    qtbot.waitUntil(lambda: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]

    assert len(overlay._render_lines) == 1
    assert overlay._render_lines[0].text == "Bonjour"
    overlay.shutdown()


def test_overlay_moves_previous_current_into_history(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=3), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    seg1 = _translated("one", "un")
    ui_q.put(seg1)
    qtbot.waitUntil(lambda: overlay._current is seg1, timeout=2000)  # type: ignore[attr-defined]

    seg2 = _translated("two", "deux")
    ui_q.put(seg2)
    qtbot.waitUntil(lambda: overlay._current is seg2, timeout=2000)  # type: ignore[attr-defined]

    assert overlay._history == [seg1]
    overlay.shutdown()


def test_overlay_history_bounded_by_config(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=1), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    segments = [_translated(f"seg{i}", f"trad{i}") for i in range(3)]
    for seg in segments:
        ui_q.put(seg)
        qtbot.waitUntil(lambda seg=seg: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]

    # Only the most recently displaced segment (seg1) should remain in history.
    assert overlay._history == [segments[1]]
    assert overlay._current is segments[2]
    overlay.shutdown()


def test_overlay_history_zero_keeps_only_current(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=0), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    seg1 = _translated("one", "un")
    ui_q.put(seg1)
    qtbot.waitUntil(lambda: overlay._current is seg1, timeout=2000)  # type: ignore[attr-defined]
    seg2 = _translated("two", "deux")
    ui_q.put(seg2)
    qtbot.waitUntil(lambda: overlay._current is seg2, timeout=2000)  # type: ignore[attr-defined]

    assert overlay._history == []
    overlay.shutdown()


# --- Overlay widget: pause/resume shortcut ---------------------------------


def test_overlay_pause_stops_consuming_queue(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    overlay.show()
    qtbot.waitExposed(overlay)  # type: ignore[attr-defined]

    overlay.toggle_pause()
    assert overlay._paused is True

    seg = _translated("Hello", "Bonjour")
    ui_q.put(seg)
    qtbot.wait(150)  # type: ignore[attr-defined]
    assert overlay._current is None
    assert not ui_q.empty()

    overlay.toggle_pause()
    assert overlay._paused is False
    qtbot.waitUntil(lambda: overlay._current is seg, timeout=2000)  # type: ignore[attr-defined]
    overlay.shutdown()


def test_overlay_shortcut_configured_and_wired_to_toggle_pause(qtbot: object) -> None:
    """Shortcut wiring, exercised without a real key event.

    A genuine qtbot.keyClick() only reaches QShortcut if Qt considers the
    window/application "active" (WindowShortcut/ApplicationShortcut
    context). In this sandboxed environment QApplication never receives
    real OS window activation (isActiveWindow()/QApplication.activeWindow()
    stay False/None even right after show()+waitExposed), so any such test
    would be exercising the test harness's window-manager access rather than
    this module's logic. What IS verified here, without depending on
    activation: the shortcut carries the configured key sequence, and its
    activated signal is wired to toggle_pause (emitting it directly, the
    same signal QShortcut itself would emit once Qt's activation gate lets
    the key event through).
    """
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20, pause_shortcut="Ctrl+Alt+P")
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    assert overlay._pause_shortcut.key() == QKeySequence("Ctrl+Alt+P")
    assert overlay._pause_shortcut.context() == Qt.ShortcutContext.ApplicationShortcut

    overlay._pause_shortcut.activated.emit()
    assert overlay._paused is True

    overlay.shutdown()


# --- scrolling, dragging, resizing, closing --------------------------------


def _fill(overlay: Overlay, ui_q: "queue.Queue[TranslatedSegment]", count: int) -> None:
    """Push `count` segments through the overlay, draining as we go.

    make_ui_queue() is bounded (maxsize=32, see livecap/contract.py), so a
    naive fill of more than 32 items would block the producer forever: the
    only consumer is _poll_ui_queue, which we call here rather than relying
    on the widget's QTimer (no event loop is spun in these tests).
    """
    for i in range(count):
        ui_q.put(_translated(f"english {i}", f"francais {i}"))
        if ui_q.full():
            overlay._poll_ui_queue()
    overlay._poll_ui_queue()


def test_transcription_notice_leaves_latest_caption_visible_in_one_line(qtbot):
    from livecap.translator import TRANSCRIPTION_ONLY_MESSAGE

    ui = make_ui_queue()
    overlay = Overlay(_config(font_size=29), ui)
    qtbot.addWidget(overlay)
    overlay._manual_size = (240, 60)
    overlay.set_status(TRANSCRIPTION_ONLY_MESSAGE)
    assert overlay._render_lines[0].text == TRANSCRIPTION_ONLY_MESSAGE
    ui.put(_translated("Bonjour", "", lang="fr"))
    overlay._poll_ui_queue()
    assert overlay._visible_lines == 1
    assert overlay._wrapped_lines[overlay._scroll_offset].text == "Bonjour"
    overlay.shutdown()


def test_overlay_keeps_long_history_and_caps_visible_lines(qtbot: object) -> None:
    """With a large history the panel stops growing and scrolls instead."""
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    _fill(overlay, ui_q, 200)

    assert len(overlay._render_lines) > overlay._visible_lines
    # Auto-follow keeps the newest line in the viewport.
    assert overlay._stick_to_bottom is True
    assert overlay._scroll_offset == len(overlay._render_lines) - overlay._visible_lines
    overlay.shutdown()


def test_overlay_scroll_up_disables_autofollow_and_bottom_rearms_it(
    qtbot: object,
) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    _fill(overlay, ui_q, 100)
    bottom = overlay._scroll_offset

    overlay.scroll_by(-10)
    assert overlay._scroll_offset == bottom - 10
    assert overlay._stick_to_bottom is False

    overlay.scroll_by(1000)  # clamped to the bottom
    assert overlay._scroll_offset == bottom
    assert overlay._stick_to_bottom is True
    overlay.shutdown()


def test_overlay_scroll_offset_clamped_to_zero(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    _fill(overlay, ui_q, 50)

    overlay.scroll_by(-10_000)
    assert overlay._scroll_offset == 0
    overlay.shutdown()


def test_overlay_manual_anchor_survives_relayout(qtbot: object) -> None:
    """A dragged panel keeps its own bottom anchor as new segments arrive."""
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    overlay.move(300, 200)
    overlay._remember_manual_anchor()
    anchor = overlay._manual_anchor
    assert anchor is not None

    _fill(overlay, ui_q, 5)

    assert overlay.x() == anchor[0]
    assert overlay.y() + overlay.height() == anchor[1]
    overlay.shutdown()


def test_overlay_reset_position_clears_manual_anchor_and_size(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    overlay.move(500, 400)
    overlay._remember_manual_anchor()
    overlay._manual_size = (400, 300)

    overlay.reset_position()

    assert overlay._manual_anchor is None
    assert overlay._manual_size is None
    overlay.shutdown()


def test_overlay_manual_size_overrides_content_geometry(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    _fill(overlay, ui_q, 3)

    overlay._manual_size = (640, 320)
    overlay._relayout()

    assert overlay.width() == 640
    assert overlay.height() == 320
    overlay.shutdown()


def test_overlay_close_button_and_grip_are_inside_the_panel(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    overlay._manual_size = (600, 300)
    overlay._relayout()

    assert overlay.rect().contains(overlay.close_button_rect())
    assert overlay.rect().contains(overlay.resize_grip_rect())
    # The two hit areas must never overlap, or the X would also resize.
    assert not overlay.close_button_rect().intersects(overlay.resize_grip_rect())
    overlay.shutdown()


def test_window_close_also_requests_application_exit(qtbot):
    overlay = Overlay(_config(), make_ui_queue())
    qtbot.addWidget(overlay)
    overlay.show()
    with qtbot.waitSignal(overlay.close_requested):
        overlay.close()


def test_overlay_request_close_emits_signal(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    emitted: list[bool] = []
    overlay.close_requested.connect(lambda: emitted.append(True))

    overlay.request_close()

    assert emitted == [True]
    overlay.shutdown()


def test_overlay_quit_shortcut_wired_to_request_close(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    emitted: list[bool] = []
    overlay.close_requested.connect(lambda: emitted.append(True))

    assert overlay._quit_shortcut.key() == QKeySequence("Ctrl+Alt+Q")
    overlay._quit_shortcut.activated.emit()

    assert emitted == [True]
    overlay.shutdown()


# --- roue dentee et taille de police a chaud -------------------------------


def test_gear_button_inside_panel_and_disjoint_from_other_hit_areas(
    qtbot: object,
) -> None:
    """La roue ne doit chevaucher ni la croix ni la poignee de redimensionnement."""
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    overlay._manual_size = (600, 300)
    overlay._relayout()

    gear = overlay.gear_button_rect()
    assert overlay.rect().contains(gear)
    assert not gear.intersects(overlay.close_button_rect())
    assert not gear.intersects(overlay.resize_grip_rect())
    # La roue est a GAUCHE de la croix (ordre visuel attendu).
    assert gear.right() < overlay.close_button_rect().left()
    overlay.shutdown()


def test_clicking_gear_emits_settings_requested(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    emitted: list[bool] = []
    overlay.settings_requested.connect(lambda: emitted.append(True))

    qtbot.mouseClick(  # type: ignore[attr-defined]
        overlay,
        Qt.MouseButton.LeftButton,
        pos=overlay.gear_button_rect().center(),
    )

    assert emitted == [True]
    overlay.shutdown()


def test_clicking_gear_does_not_close_the_overlay(qtbot: object) -> None:
    """Les zones sont voisines: un clic roue ne doit jamais fermer l'outil."""
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    closed: list[bool] = []
    overlay.close_requested.connect(lambda: closed.append(True))

    qtbot.mouseClick(  # type: ignore[attr-defined]
        overlay,
        Qt.MouseButton.LeftButton,
        pos=overlay.gear_button_rect().center(),
    )

    assert closed == []
    overlay.shutdown()


def test_clicking_gear_does_not_start_a_drag(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    qtbot.mousePress(  # type: ignore[attr-defined]
        overlay,
        Qt.MouseButton.LeftButton,
        pos=overlay.gear_button_rect().center(),
    )

    assert overlay._drag_origin is None
    assert overlay._manual_anchor is None
    overlay.shutdown()


def test_windows_settings_hotkey_leaves_altgr_s_available(monkeypatch):
    from unittest.mock import Mock
    from livecap import overlay

    windll = Mock()
    windll.user32.RegisterHotKey.return_value = 0
    monkeypatch.setattr(overlay.sys, "platform", "win32")
    monkeypatch.setattr(overlay.ctypes, "windll", windll, raising=False)
    hotkey = overlay._SettingsHotkey(Mock())
    # MOD_NOREPEAT | MOD_CONTROL | MOD_SHIFT, VK_F11
    windll.user32.RegisterHotKey.assert_called_once_with(None, hotkey.hotkey_id, 0x4006, 0x7A)


@pytest.mark.parametrize("click_through", [False, True])
def test_settings_shortcut_requests_panel(qtbot, click_through):
    overlay = Overlay(_config(click_through=click_through), make_ui_queue())
    qtbot.addWidget(overlay)
    keys = overlay.findChildren(QShortcut)
    assert QKeySequence("Ctrl+Alt+S") not in [s.key() for s in keys]
    shortcuts = [s for s in keys if s.key() == QKeySequence("Ctrl+Shift+F11")]
    assert len(shortcuts) == 1
    assert shortcuts[0].context() == Qt.ShortcutContext.ApplicationShortcut
    with qtbot.waitSignal(overlay.settings_requested):
        shortcuts[0].activated.emit()
    overlay.shutdown()


@pytest.mark.parametrize("click_through", [False, True])
def test_click_through_handles_windows_settings_message(qtbot, click_through):
    from ctypes import addressof, wintypes

    overlay = Overlay(_config(click_through=click_through), make_ui_queue())
    qtbot.addWidget(overlay)
    assert overlay._hotkey is not None
    message = wintypes.MSG()
    message.message = 0x0312  # WM_HOTKEY
    message.wParam = overlay._hotkey.hotkey_id
    with qtbot.waitSignal(overlay.settings_requested):
        overlay._hotkey.nativeEventFilter(b"windows_dispatcher_MSG", addressof(message))
    overlay.shutdown()


def test_shipped_font_keeps_legacy_size_without_user_settings(qtbot):
    from pathlib import Path
    from PyQt6.QtGui import QFontInfo
    from livecap.config import load_config

    base = Path(__file__).resolve().parents[1] / "config.yaml"
    overlay = Overlay(load_config(base, overrides_path=None).overlay, make_ui_queue())
    qtbot.addWidget(overlay)
    expected = QFontInfo(QFont("Segoe UI", 22, QFont.Weight.Bold)).pixelSize()
    assert overlay._font.pixelSize() == expected
    overlay.shutdown()


def test_unmarked_config_preserves_points_and_explicit_pixels_are_literal(qtbot, tmp_path):
    from pathlib import Path
    from PyQt6.QtGui import QFontInfo
    from livecap.config import load_config

    base = Path(__file__).resolve().parents[1] / "config.yaml"
    original = base.read_text(encoding="utf-8").replace("  font_size_unit: pt\n", "")
    path = tmp_path / "custom.yaml"
    for unit, size in (("", QFontInfo(QFont("Segoe UI", 30, QFont.Weight.Bold)).pixelSize()),
                       ("\n  font_size_unit: px", 30)):
        path.write_text(original.replace("font_size: 22", "font_size: 30" + unit), encoding="utf-8")
        overlay = Overlay(load_config(path, overrides_path=None).overlay, make_ui_queue())
        qtbot.addWidget(overlay)
        assert overlay._font.pixelSize() == size
        overlay.shutdown()


def test_saved_point_size_keeps_visible_height_after_upgrade(qtbot, tmp_path):
    from PyQt6.QtGui import QFontInfo
    from livecap.config import load_config, save_settings_override
    from pathlib import Path

    base = Path(__file__).resolve().parents[1] / "config.yaml"
    saved = tmp_path / "settings.local.yaml"
    saved.write_text("overlay:\n  font_size: 30\n", encoding="utf-8")
    overlay = Overlay(load_config(base, saved).overlay, make_ui_queue())
    qtbot.addWidget(overlay)
    size = QFontInfo(QFont("Segoe UI", 30, QFont.Weight.Bold)).pixelSize()
    assert overlay._font.pixelSize() == size
    save_settings_override({"overlay": {"font_size": size}}, saved, base)
    reopened = Overlay(load_config(base, saved).overlay, make_ui_queue())
    qtbot.addWidget(reopened)
    assert reopened._font.pixelSize() == size
    overlay.shutdown()
    reopened.shutdown()


def test_set_font_size_updates_font_and_config(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(font_size=22), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    assert overlay._font.pixelSize() == 22
    overlay.set_font_size(34)

    assert overlay._font.pixelSize() == 34
    # config.font_size pilote l'epaisseur du contour dans paintEvent: il doit suivre.
    assert overlay._config.font_size == 34
    overlay.shutdown()


def test_set_font_size_rejects_non_positive(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]

    with pytest.raises(ValueError):
        overlay.set_font_size(0)
    overlay.shutdown()


def test_set_font_size_relayouts_taller_lines(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(font_size=14), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    _fill(overlay, ui_q, 2)
    small_height = overlay.height()

    overlay.set_font_size(40)

    assert overlay.height() > small_height
    overlay.shutdown()


# --- retour a la ligne -----------------------------------------------------


def _metrics(font_size: int = 20) -> QFontMetrics:
    return QFontMetrics(QFont("Segoe UI", font_size, QFont.Weight.Bold))


def test_wrap_text_keeps_short_line_intact() -> None:
    metrics = _metrics()
    text = "Bonjour"
    assert wrap_text(text, metrics, metrics.horizontalAdvance(text) + 10) == [text]


def test_wrap_text_empty_string_is_one_row() -> None:
    assert wrap_text("", _metrics(), 500) == [""]


def test_wrap_text_splits_on_spaces_and_loses_nothing() -> None:
    metrics = _metrics()
    text = "Pouvez-vous confirmer le calendrier de migration avant la fin du mois"
    lines = wrap_text(text, metrics, metrics.horizontalAdvance("Pouvez-vous confirmer"))

    assert len(lines) > 1
    # Aucun mot ne doit disparaitre au passage.
    assert " ".join(lines).split() == text.split()


def test_wrap_text_every_line_fits_the_width() -> None:
    metrics = _metrics()
    max_width = metrics.horizontalAdvance("abcdefghij")
    text = "Can you confirm the data migration schedule before the end of the month"

    for line in wrap_text(text, metrics, max_width):
        assert metrics.horizontalAdvance(line) <= max_width


def test_wrap_text_breaks_a_word_longer_than_the_width() -> None:
    """Un mot indivisible ne doit ni deborder ni boucler a l'infini."""
    metrics = _metrics()
    word = "Donaudampfschiffahrtselektrizitaetenhauptbetriebswerk"
    max_width = metrics.horizontalAdvance("abcde")

    lines = wrap_text(word, metrics, max_width)

    assert len(lines) > 1
    assert "".join(lines) == word
    for line in lines:
        assert metrics.horizontalAdvance(line) <= max_width


def test_wrap_text_survives_absurdly_narrow_width() -> None:
    lines = wrap_text("abc def", _metrics(), 1)
    assert lines  # ne boucle pas, ne leve pas
    assert "".join(lines).replace(" ", "") == "abcdef"


def test_narrow_overlay_wraps_instead_of_truncating(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(font_size=20), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    ui_q.put(
        _translated(
            "Can you confirm the data migration schedule before the end of the month?",
            "Pouvez-vous confirmer le calendrier de migration avant la fin du mois ?",
        )
    )
    overlay._poll_ui_queue()

    overlay._manual_size = (300, 400)
    overlay._relayout()

    # 2 lignes logiques (VO + traduction) deviennent plusieurs lignes visuelles.
    assert len(overlay._render_lines) == 2
    assert len(overlay._wrapped_lines) > 2
    # Et plus aucune ellipse: le texte est enroule, pas tronque.
    assert not any("…" in line.text for line in overlay._wrapped_lines)
    overlay.shutdown()


def test_widening_the_overlay_reflows_back(qtbot: object) -> None:
    ui_q = make_ui_queue()
    overlay = Overlay(_config(font_size=20), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    ui_q.put(_translated("A fairly long English sentence here.", "Une phrase assez longue."))
    overlay._poll_ui_queue()

    overlay._manual_size = (280, 400)
    overlay._relayout()
    narrow_rows = len(overlay._wrapped_lines)

    overlay._manual_size = (1200, 400)
    overlay._relayout()

    assert len(overlay._wrapped_lines) < narrow_rows
    overlay.shutdown()


def test_scroll_counts_wrapped_rows_not_logical_lines(qtbot: object) -> None:
    """Le scroll doit porter sur les lignes affichees, sinon la fin est inatteignable."""
    ui_q = make_ui_queue()
    overlay = Overlay(_config(font_size=20, history=400), ui_q, poll_interval_ms=20)
    qtbot.addWidget(overlay)  # type: ignore[attr-defined]
    assert overlay._font.pixelSize() == 20
    for i in range(40):
        ui_q.put(_translated(f"A sentence long enough to wrap on a narrow panel {i}", f"Phrase {i}"))
        overlay._poll_ui_queue()

    overlay._manual_size = (300, 200)
    overlay._relayout()

    assert len(overlay._wrapped_lines) > len(overlay._render_lines)
    assert overlay._scroll_offset == len(overlay._wrapped_lines) - overlay._visible_lines
    overlay.shutdown()
