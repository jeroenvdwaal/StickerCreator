"""Headless canvas-tool state machine for the image viewer — no QWidget.

The viewer's tool strip lets the user pick an interaction mode (pan, mark
foreground, mark background). What a mouse click *means* — pan it, or place a
positive/negative prompt point — depends on that mode plus the raw button and
modifiers. That rule used to live inline in ``ImageViewer.eventFilter`` tangled
with scene-mapping and Qt event plumbing, so it could only be exercised by
driving a real viewport.

This module owns just the decision logic: the current mode, the legal mode
transitions, and the mapping ``(button, shift) -> point label | ignore`` for a
click. It depends on nothing but plain ints, so it is unit testable without a
``QApplication``. The viewer holds an instance, mirrors mode changes into it,
and consults :meth:`CanvasTool.resolve_click` from its event filter.
"""

from __future__ import annotations

from dataclasses import dataclass

# Annotation modes — mirrored as class attributes on ImageViewer for the
# public/back-compatible surface; defined here as the single source of truth.
MODE_PAN = 0
MODE_ADD_POSITIVE = 1
MODE_ADD_NEGATIVE = 2

_MODES = (MODE_PAN, MODE_ADD_POSITIVE, MODE_ADD_NEGATIVE)

# Point roles (labels emitted to the session).
POSITIVE = 1
NEGATIVE = 0


@dataclass(frozen=True)
class Click:
    """A raw pointer press, reduced to the bits the tool cares about.

    ``left``/``right`` are the pressed button; ``shift`` is whether the Shift
    modifier was held. Middle/other buttons are simply neither left nor right.
    """

    left: bool
    right: bool
    shift: bool


class CanvasTool:
    """Mode state + click-to-label rule for the annotation canvas.

    Holds the active annotation mode and answers two questions the viewer asks:
    whether a requested mode change is legal (and applies it), and what a given
    click should do — place a positive point, a negative point, or be ignored
    (left to the view for panning).
    """

    def __init__(self, mode: int = MODE_PAN) -> None:
        self._mode = mode if mode in _MODES else MODE_PAN

    @property
    def mode(self) -> int:
        """The current annotation mode."""
        return self._mode

    def is_pan(self) -> bool:
        """True when the canvas is in pan/zoom mode (no point placement)."""
        return self._mode == MODE_PAN

    def set_mode(self, mode: int) -> bool:
        """Switch mode if ``mode`` is valid; return whether it was applied."""
        if mode not in _MODES:
            return False
        self._mode = mode
        return True

    def hover_label(self) -> int | None:
        """Label a hover preview would represent, or None in pan mode.

        Used to colour the ghost cursor: positive (green) in foreground mode,
        negative (red) in background mode, nothing while panning.
        """
        if self._mode == MODE_ADD_POSITIVE:
            return POSITIVE
        if self._mode == MODE_ADD_NEGATIVE:
            return NEGATIVE
        return None

    def resolve_click(self, click: Click) -> int | None:
        """Map a raw click to the point label to emit, or None to ignore it.

        The rule, in priority order:

        * right-click, or Shift+left-click, always means *negative* — the
          background shortcut works regardless of the active mode;
        * a plain left-click places a point matching the active add-mode
          (positive in foreground mode, negative in background mode);
        * anything else (left-click while panning, middle-click, …) returns
          None so the viewport can pan/zoom natively.
        """
        if click.right or (click.left and click.shift):
            return NEGATIVE
        if click.left and self._mode != MODE_PAN:
            return POSITIVE if self._mode == MODE_ADD_POSITIVE else NEGATIVE
        return None
