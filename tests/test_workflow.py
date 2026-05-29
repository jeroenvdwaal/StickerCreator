"""Integration tests for StickerWorkflow — the session ↔ segmenter loop.

These drive the whole click → segment → mask → sticker path with a real
``Segmenter`` facade (background thread) backed by a ``FakeEngine``, but no
``QMainWindow``. They are the regression net for the wiring that used to live
as relay slots on the window: if the workflow stops dispatching, or stops
feeding masks back into the session, the sticker never appears and these fail.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.requires_qt

from sticker_creator.segmentation.segmenter import Segmenter
from sticker_creator.session import StickerSession
from sticker_creator.workflow import StickerWorkflow

from tests.test_segmenter_engine import FakeEngine, fake_settings  # noqa: F401


@pytest.fixture
def image_and_mask():
    image = np.full((300, 300, 3), 64, dtype=np.uint8)
    image[50:250, 60:240] = [200, 30, 30]
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[50:250, 60:240] = 1
    return image, mask


def test_click_runs_segmenter_and_produces_sticker(
    qtbot, model_dir, fake_settings, image_and_mask  # noqa: F811
):
    image, mask = image_and_mask
    session = StickerSession()
    segmenter = Segmenter(engine=FakeEngine(model_dir, mask=mask))
    workflow = StickerWorkflow(session, segmenter)
    assert workflow is not None  # keep a reference: a parentless QObject is GC'd
    try:
        with qtbot.waitSignal(segmenter.model_loaded, timeout=2000):
            segmenter.load_model("sam2.1_hiera_tiny")

        session.set_image(image)
        # A click should travel: session.segment_requested → workflow →
        # segmenter.segment (thread) → mask_ready → session.set_mask → sticker.
        with qtbot.waitSignal(session.sticker_changed, timeout=2000):
            session.add_prompt(150, 150, session.POSITIVE)

        assert session.has_sticker is True
    finally:
        segmenter.shutdown()


def test_round_emits_busy_then_finished_with_elapsed(
    qtbot, model_dir, fake_settings, image_and_mask  # noqa: F811
):
    """The workflow owns the round: busy True around the segment, busy False
    when it returns, and an elapsed time reported from an injected clock."""
    image, mask = image_and_mask
    session = StickerSession()
    segmenter = Segmenter(engine=FakeEngine(model_dir, mask=mask))
    # Injected clock: first read (round start) → 10.0, next (mask) → 10.5, so
    # the round reports exactly 0.5s without depending on the wall clock.
    ticks = iter([10.0, 10.5])
    workflow = StickerWorkflow(session, segmenter, clock=lambda: next(ticks))
    busy_states: list[bool] = []
    elapsed: list[float] = []
    workflow.busy_changed.connect(busy_states.append)
    workflow.segmentation_finished.connect(elapsed.append)
    try:
        with qtbot.waitSignal(segmenter.model_loaded, timeout=2000):
            segmenter.load_model("sam2.1_hiera_tiny")

        session.set_image(image)
        # The round ends with processing_finished (busy False), which arrives
        # over the thread after mask_ready (segmentation_finished). Wait on the
        # last event so both have been delivered before asserting.
        with qtbot.waitSignal(segmenter.processing_finished, timeout=2000):
            session.add_prompt(150, 150, session.POSITIVE)

        assert busy_states == [True, False]
        assert elapsed == [0.5]
    finally:
        segmenter.shutdown()


def test_click_without_model_signals_model_required(
    qtbot, model_dir, fake_settings, image_and_mask  # noqa: F811
):
    image, _ = image_and_mask
    session = StickerSession()
    segmenter = Segmenter(engine=FakeEngine(model_dir))  # never loaded
    workflow = StickerWorkflow(session, segmenter)
    try:
        prompted = []
        workflow.model_required.connect(lambda: prompted.append(True))
        busy_states: list[bool] = []
        workflow.busy_changed.connect(busy_states.append)
        segment_calls = []
        segmenter._segment_requested.connect(lambda *a: segment_calls.append(a))

        session.set_image(image)
        session.add_prompt(150, 150, session.POSITIVE)

        assert prompted == [True]      # the no-model prompt fired
        assert segment_calls == []     # nothing dispatched to the segmenter
        assert busy_states == []       # gated out — no round, no busy toggle
        assert session.has_sticker is False
    finally:
        segmenter.shutdown()
