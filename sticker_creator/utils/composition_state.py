"""Headless form-state for the inspector's composition controls.

The inspector panel packs its five composition controls (border toggle +
width, balloon text + style, preview background) into a single
:class:`StickerOptions`. This module holds that form state as a plain
dataclass and performs the state -> :class:`StickerOptions` translation,
free of any ``QWidget`` — so the mapping is unit-testable without a
``QApplication``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .balloon_renderer import STYLE_AUTO
from .sticker_border import BACKGROUND_TRANSPARENT
from .sticker_pipeline import StickerOptions


@dataclass(frozen=True)
class CompositionState:
    """Snapshot of the inspector form controls.

    The field names and defaults mirror :class:`StickerOptions` so the
    translation in :meth:`to_options` is a straightforward projection.
    """

    border_enabled: bool = True
    border_width: int = 7
    balloon_text: str = ""
    balloon_style: str = STYLE_AUTO
    background: str = BACKGROUND_TRANSPARENT

    def to_options(self) -> StickerOptions:
        """Build the :class:`StickerOptions` described by this state."""
        return StickerOptions(
            border_enabled=self.border_enabled,
            border_width=self.border_width,
            balloon_text=self.balloon_text,
            balloon_style=self.balloon_style,
            background=self.background,
        )
