"""Tests for the headless canvas-tool state machine.

These lock the click→label rule and mode transitions extracted from
``ImageViewer`` into ``sticker_creator.widgets.canvas_tool``. No QApplication
is needed — the whole point of the extraction is that this logic is testable
without instantiating the canvas.
"""

from sticker_creator.widgets.canvas_tool import (
    Click,
    CanvasTool,
    MODE_PAN,
    MODE_ADD_POSITIVE,
    MODE_ADD_NEGATIVE,
    POSITIVE,
    NEGATIVE,
)


def _left(shift: bool = False) -> Click:
    return Click(left=True, right=False, shift=shift)


def _right() -> Click:
    return Click(left=False, right=True, shift=False)


def _middle() -> Click:
    return Click(left=False, right=False, shift=False)


class TestModeState:
    def test_default_mode_is_pan(self):
        assert CanvasTool().mode == MODE_PAN
        assert CanvasTool().is_pan() is True

    def test_set_mode_valid_applies_and_returns_true(self):
        tool = CanvasTool()
        assert tool.set_mode(MODE_ADD_POSITIVE) is True
        assert tool.mode == MODE_ADD_POSITIVE
        assert tool.is_pan() is False

    def test_set_mode_invalid_is_rejected_and_keeps_mode(self):
        tool = CanvasTool(MODE_ADD_NEGATIVE)
        assert tool.set_mode(999) is False
        assert tool.mode == MODE_ADD_NEGATIVE

    def test_constructor_clamps_invalid_mode_to_pan(self):
        assert CanvasTool(42).mode == MODE_PAN


class TestHoverLabel:
    def test_pan_has_no_hover(self):
        assert CanvasTool(MODE_PAN).hover_label() is None

    def test_foreground_hover_is_positive(self):
        assert CanvasTool(MODE_ADD_POSITIVE).hover_label() == POSITIVE

    def test_background_hover_is_negative(self):
        assert CanvasTool(MODE_ADD_NEGATIVE).hover_label() == NEGATIVE


class TestResolveClick:
    def test_right_click_is_always_negative(self):
        for mode in (MODE_PAN, MODE_ADD_POSITIVE, MODE_ADD_NEGATIVE):
            assert CanvasTool(mode).resolve_click(_right()) == NEGATIVE

    def test_shift_left_is_always_negative(self):
        for mode in (MODE_PAN, MODE_ADD_POSITIVE, MODE_ADD_NEGATIVE):
            assert CanvasTool(mode).resolve_click(_left(shift=True)) == NEGATIVE

    def test_left_in_foreground_is_positive(self):
        assert CanvasTool(MODE_ADD_POSITIVE).resolve_click(_left()) == POSITIVE

    def test_left_in_background_is_negative(self):
        assert CanvasTool(MODE_ADD_NEGATIVE).resolve_click(_left()) == NEGATIVE

    def test_left_in_pan_is_ignored(self):
        assert CanvasTool(MODE_PAN).resolve_click(_left()) is None

    def test_middle_click_is_ignored_in_every_mode(self):
        for mode in (MODE_PAN, MODE_ADD_POSITIVE, MODE_ADD_NEGATIVE):
            assert CanvasTool(mode).resolve_click(_middle()) is None

    def test_shift_overrides_foreground_to_negative(self):
        # The background shortcut wins even when foreground mode is active.
        tool = CanvasTool(MODE_ADD_POSITIVE)
        assert tool.resolve_click(_left(shift=True)) == NEGATIVE
