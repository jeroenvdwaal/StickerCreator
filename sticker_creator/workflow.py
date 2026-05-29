"""The sticker workflow — routing between the session and the segmenter.

:class:`StickerSession` owns the document state and emits
:data:`~sticker_creator.session.StickerSession.segment_requested` when a click
should re-run segmentation; the :class:`~sticker_creator.segmentation.segmenter.Segmenter`
runs SAM 2 off-thread and emits ``mask_ready`` when done. Neither knows about
the other. This module is the one place that joins them, and it owns the whole
segmentation *round* — the click → segment → mask → sticker loop plus its
lifecycle:

* a segmentation request is dispatched to the segmenter only when a model is
  loaded — otherwise :data:`model_required` fires so the UI can prompt;
* a mask coming back from the segmenter is fed into the session, which
  re-derives the sticker;
* the round's busy state and elapsed time are tracked here and surfaced as
  signals (:data:`busy_changed`, :data:`segmentation_finished`) so the window
  is left with pure view updates — toggling the spinner and showing status —
  rather than owning the orchestration or the timing math.

That orchestration used to live as relay + feedback slots on ``MainWindow``
(``_on_seg_started`` / ``_on_seg_finished`` / ``_on_mask_ready`` and a fragile
``_seg_start_time`` window attribute), which made the loop only reachable
through a ``QMainWindow``. Here it is a small ``QObject`` seam: a test
constructs a session + a ``Segmenter(engine=FakeEngine)`` and drives a click
end-to-end with no window and no event loop of its own.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from sticker_creator.segmentation.segmenter import Segmenter
from sticker_creator.session import StickerSession


class StickerWorkflow(QObject):
    """Joins :class:`StickerSession` to :class:`Segmenter` and owns the round.

    Signals:
        model_required(): a segmentation was requested while no model is
            loaded; the UI should prompt the user to install/select one.
        busy_changed(bool): the segmentation round started (``True``) or
            finished (``False``); the UI toggles its busy spinner from this.
        segmentation_finished(float): a mask came back; the argument is the
            elapsed wall-clock time of the round in seconds, for status text.
    """

    model_required = Signal()
    busy_changed = Signal(bool)
    segmentation_finished = Signal(float)

    def __init__(
        self,
        session: StickerSession,
        segmenter: Segmenter,
        parent: QObject | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._segmenter = segmenter
        # Injectable so a headless test can assert the elapsed-time round
        # without depending on the wall clock; defaults to a real monotonic
        # clock for app use.
        self._clock = clock
        self._round_start: float | None = None

        # session click → segment ; segmenter result → session re-derive.
        session.segment_requested.connect(self._dispatch_segment)
        segmenter.mask_ready.connect(session.set_mask)

        # Round lifecycle: busy on/off + timing live here, not on the window.
        segmenter.processing_started.connect(self._on_processing_started)
        segmenter.processing_finished.connect(self._on_processing_finished)
        segmenter.mask_ready.connect(self._on_mask_ready)

    @Slot(object, object)
    def _dispatch_segment(self, image: np.ndarray, points: list[dict]) -> None:
        """Run the segmenter for this request, or signal that a model is missing."""
        if self._segmenter.active_model_name is None:
            self.model_required.emit()
            return
        self._segmenter.segment(image=image, points=points)

    @Slot()
    def _on_processing_started(self) -> None:
        self._round_start = self._clock()
        self.busy_changed.emit(True)

    @Slot()
    def _on_processing_finished(self) -> None:
        self.busy_changed.emit(False)

    @Slot(object)
    def _on_mask_ready(self, _mask: object) -> None:
        # The mask is fed into the session by the direct connection above; here
        # we only report the round-trip time so the UI can show status.
        if self._round_start is not None:
            elapsed = self._clock() - self._round_start
            self._round_start = None
            self.segmentation_finished.emit(elapsed)
