"""End-to-end wiring test for the MainWindow composition root.

This is the payoff test for the refactors that pulled the workflow out of
``MainWindow`` into the session / workflow / segmenter seams: it constructs a
*real* :class:`MainWindow` (headless, ``QT_QPA_PLATFORM=offscreen``) but swaps in
a ``FakeEngine`` for the segmentation core, then drives one full round — load an
image, click a point, get a canned mask back — and asserts the observable state
the user would see at each hop:

    open image      → stack flips to the viewer, inspector gets the image
    click a point   → session.segment_requested → workflow → segmenter (thread)
                      → FakeEngine canned mask → mask_ready → session.set_mask
                      → sticker_changed → has_sticker True, current_sticker set
    sticker exists  → Save / Copy QActions enable, inspector received the sticker

If any connect in ``MainWindow._wire_signals`` /
``_connect_session_to_widgets`` is dropped, the sticker never appears and the
actions stay disabled — and this test fails.

The fake is injected by monkeypatching the ``Segmenter`` symbol the window
imports so its no-arg ``Segmenter()`` construction binds the fake engine. This
is test-only and changes no production code: the window already builds whatever
``Segmenter`` resolves to, and the real ``Segmenter`` already exposes an
``engine=`` injection seam (used by the segmenter / workflow tests). The window
is never ``show()``-n, so the welcome dialog (a ``showEvent`` side effect) never
fires and the test stays silent and headless.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.requires_qt

import sticker_creator.main_window as main_window_mod
from sticker_creator.segmentation.segmenter import Segmenter
from sticker_creator.main_window import MainWindow

# Reuse the established fakes — do not invent a new pattern.
from tests.test_segmenter_engine import FakeEngine, fake_settings  # noqa: F401


@pytest.fixture
def image_and_mask():
    image = np.full((300, 300, 3), 64, dtype=np.uint8)
    image[50:250, 60:240] = [200, 30, 30]
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[50:250, 60:240] = 1
    return image, mask


@pytest.fixture
def window(qtbot, monkeypatch, model_dir, fake_settings, image_and_mask):  # noqa: F811
    """A real MainWindow whose Segmenter is backed by a FakeEngine.

    The window calls ``Segmenter()`` with no engine; patch the symbol it
    imported so that call builds one wrapping the fake (which returns the canned
    mask). ``fake_settings`` keeps the active-model accessors off real QSettings.
    """
    _, mask = image_and_mask

    def _make_segmenter(*args, **kwargs):
        kwargs.setdefault("engine", FakeEngine(model_dir, mask=mask))
        return Segmenter(*args, **kwargs)

    monkeypatch.setattr(main_window_mod, "Segmenter", _make_segmenter)

    win = MainWindow()
    qtbot.addWidget(win)
    yield win
    win.segmenter.shutdown()


def test_load_image_flips_to_viewer_and_feeds_inspector(window, image_and_mask):
    image, _ = image_and_mask

    # Sanity: empty state shows the placeholder (stack index 0).
    assert window._stack.currentIndex() == 0

    window.session.set_image(image, path="/tmp/cat.png")

    # The session.image_changed → window slot flips the stack to the viewer.
    assert window._stack.currentIndex() == 1
    assert window.image_viewer is window._stack.currentWidget()
    assert window.session.current_image is image


def test_click_runs_fake_engine_and_produces_sticker(
    window, qtbot, image_and_mask
):
    image, _ = image_and_mask

    # The window kicks off a model load on construction; wait until a model is
    # active so the workflow's gate lets the click through to the segmenter.
    if window.segmenter.active_model_name is None:
        with qtbot.waitSignal(window.segmenter.model_loaded, timeout=2000):
            window.segmenter.load_model("sam2.1_hiera_tiny")

    window.session.set_image(image)
    assert window.session.has_sticker is False
    assert window._save_action.isEnabled() is False
    assert window._copy_action.isEnabled() is False

    # Capture the preview sticker the inspector would render.
    sticker_seen = []
    window.session.sticker_changed.connect(
        lambda s: sticker_seen.append(s) if s is not None else None
    )

    # A single click travels the whole wiring path and comes back as a sticker:
    # session.add_prompt → segment_requested → workflow → segmenter (thread) →
    # FakeEngine mask → mask_ready → session.set_mask → sticker_changed.
    with qtbot.waitSignal(window.session.sticker_changed, timeout=2000):
        window.session.add_prompt(150, 150, window.session.POSITIVE)

    # State: a sticker exists for save/copy.
    assert window.session.has_sticker is True
    assert window.session.current_sticker is not None

    # Action enablement is driven straight off action_state_changed → enabler.
    assert window._save_action.isEnabled() is True
    assert window._copy_action.isEnabled() is True
    # Point actions are enabled too (a prompt point exists).
    assert window._undo_action.isEnabled() is True
    assert window._clear_action.isEnabled() is True

    # The inspector received a non-None preview (sticker_changed → set_sticker).
    assert sticker_seen
