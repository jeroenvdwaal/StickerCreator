"""Action enablement — turn the session's pushed state into enabled actions.

The session is the single source: it announces ``(has_prompt_points,
has_sticker)`` whenever either flag transitions. Mapping that pair onto which
toolbar/menu actions are enabled is a tiny, pure rule — undo/clear follow the
points, save/copy follow the sticker — that the window used to spell out inline
in a slot. Here it is a small binder so the rule lives in one place and can be
exercised against stand-in actions without a ``QMainWindow``.

The window builds its :class:`~PySide6.QtGui.QAction`\\ s, hands them to the
constructor, and connects :data:`StickerSession.action_state_changed` straight
to :meth:`apply` — no enablement logic left on the window.
"""

from __future__ import annotations

from typing import Protocol


class _Enableable(Protocol):
    """Anything with ``setEnabled`` — a ``QAction`` in the app, a stub in tests."""

    def setEnabled(self, enabled: bool) -> None: ...


class ActionEnabler:
    """Bind the point/sticker actions and drive their enabled state.

    ``undo`` / ``clear`` track whether prompt points exist; ``save`` / ``copy``
    track whether a sticker has been derived. (Prompt points can't exist without
    a loaded image, so ``has_points`` already implies an image.)
    """

    def __init__(
        self,
        undo: _Enableable,
        clear: _Enableable,
        save: _Enableable,
        copy: _Enableable,
    ) -> None:
        self._undo = undo
        self._clear = clear
        self._save = save
        self._copy = copy

    def apply(self, has_points: bool, has_sticker: bool) -> None:
        """Enable/disable the bound actions from the session's pushed flags."""
        self._undo.setEnabled(has_points)
        self._clear.setEnabled(has_points)
        self._save.setEnabled(has_sticker)
        self._copy.setEnabled(has_sticker)
