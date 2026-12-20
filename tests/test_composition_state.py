"""Headless tests for the CompositionState -> StickerOptions mapping.

These exercise the inspector's form-state translation without a
``QApplication``; importing CompositionState must not pull in any Qt
widgets.
"""

from __future__ import annotations

from sticker_creator.utils.balloon_renderer import STYLE_AUTO, STYLE_SHOUT
from sticker_creator.utils.composition_state import CompositionState
from sticker_creator.utils.sticker_border import (
    BACKGROUND_BLACK,
    BACKGROUND_TRANSPARENT,
    BACKGROUND_WHITE,
)
from sticker_creator.utils.sticker_pipeline import StickerOptions


class TestCompositionStateDefaults:
    def test_defaults_match_sticker_options(self):
        assert CompositionState().to_options() == StickerOptions()

    def test_default_field_values(self):
        state = CompositionState()
        assert state.border_enabled is True
        assert state.border_width == 7
        assert state.balloon_text == ""
        assert state.balloon_style == STYLE_AUTO
        assert state.background == BACKGROUND_TRANSPARENT


class TestCompositionStateMapping:
    def test_to_options_projects_all_fields(self):
        state = CompositionState(
            border_enabled=False,
            border_width=15,
            balloon_text="boom",
            balloon_style=STYLE_SHOUT,
            background=BACKGROUND_BLACK,
        )
        assert state.to_options() == StickerOptions(
            border_enabled=False,
            border_width=15,
            balloon_text="boom",
            balloon_style=STYLE_SHOUT,
            background=BACKGROUND_BLACK,
        )

    def test_border_disabled(self):
        assert CompositionState(border_enabled=False).to_options().border_enabled is False

    def test_border_width_passthrough(self):
        assert CompositionState(border_width=0).to_options().border_width == 0

    def test_background_white(self):
        assert CompositionState(background=BACKGROUND_WHITE).to_options().background == BACKGROUND_WHITE

    def test_balloon_text_and_style(self):
        options = CompositionState(
            balloon_text="hi", balloon_style=STYLE_SHOUT
        ).to_options()
        assert options.balloon_text == "hi"
        assert options.balloon_style == STYLE_SHOUT

    def test_to_options_returns_sticker_options(self):
        assert isinstance(CompositionState().to_options(), StickerOptions)


def test_module_does_not_import_qt():
    """Importing CompositionState must not drag in Qt (checked in a fresh process)."""
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import sticker_creator.utils.composition_state; "
            "sys.exit(1 if 'PySide6.QtWidgets' in sys.modules else 0)",
        ],
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode()
