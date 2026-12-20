"""Tests for ImageLoadService — the file/clipboard ingress, headless.

These drive the ingress policy with no ``QMainWindow``: a real ``StickerSession``
(the ``qapp`` fixture covers its QObject signals), the real ``ImageLoader`` for a
file on disk, and a tiny fake clipboard. They pin what used to be inline in the
window's open/paste/drop slots — decode, bail on failure, remember the source
directory, push the image into the session.

QSettings is redirected to a temp directory so asserting LAST_OPEN_DIR never
touches the developer's real settings.
"""

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from sticker_creator.image_load_service import ImageLoadService, LoadOutcome
from sticker_creator.session import StickerSession
from sticker_creator.utils.settings import Keys, get_settings


@pytest.fixture
def isolated_settings(tmp_path):
    """Redirect QSettings to a temp dir so LAST_OPEN_DIR never hits real config.

    ``get_settings()`` builds ``QSettings(ORGANIZATION, APPLICATION)`` with the
    default format; forcing the default to Ini and pointing the Ini user-scope
    path at *tmp_path* lands every read/write inside the test's temp directory.
    """
    QSettings.setPath(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        str(tmp_path / "config"),
    )
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    yield


class FakeClipboard:
    """Stand-in for ClipboardManager.paste_image()."""

    def __init__(self, image=None):
        self._image = image

    def paste_image(self):
        return self._image


@pytest.fixture
def session(qapp):
    return StickerSession()


def test_load_from_path_pushes_image_and_remembers_dir(
    session, png_file, isolated_settings
):
    service = ImageLoadService(session, clipboard=FakeClipboard())
    outcome = service.load_from_path(str(png_file))
    assert outcome == LoadOutcome(ok=True)
    assert session.current_image is not None
    assert session.image_path == str(png_file)
    assert get_settings().value(Keys.LAST_OPEN_DIR) == str(png_file.parent)


def test_load_from_path_reports_failure_without_touching_session(
    session, tmp_path, isolated_settings
):
    service = ImageLoadService(session, clipboard=FakeClipboard())
    missing = str(tmp_path / "nope.png")
    outcome = service.load_from_path(missing)
    assert outcome.ok is False
    assert outcome.failed_path == missing
    assert session.current_image is None


def test_load_from_clipboard_pushes_image_with_no_path(session, isolated_settings):
    image = np.full((10, 10, 3), 7, dtype=np.uint8)
    service = ImageLoadService(session, clipboard=FakeClipboard(image))
    outcome = service.load_from_clipboard()
    assert outcome == LoadOutcome(ok=True)
    assert session.current_image is image
    assert session.image_path is None


def test_load_from_clipboard_reports_miss(session, isolated_settings):
    service = ImageLoadService(session, clipboard=FakeClipboard(None))
    outcome = service.load_from_clipboard()
    assert outcome.ok is False
    assert outcome.failed_path is None
    assert session.current_image is None
