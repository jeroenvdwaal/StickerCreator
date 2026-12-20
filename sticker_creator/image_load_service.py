"""Loading an image into the session — the file/clipboard ingress, headless.

Two of ``MainWindow``'s slots carried the same small business logic between the
file dialog and the session: decode the bytes, bail (with a status message) when
the decode fails, remember the directory the file came from, then push the image
into the session. That is not view code — it is the ingress policy — so it lives
here as a plain service over :class:`ImageLoader`, the settings, and the session.

The window keeps the Qt-only parts (running the file dialog, the warning box) and
calls :meth:`load_from_path` / :meth:`load_from_clipboard`; the outcome is a
small :class:`LoadOutcome` the window renders. The service needs no
``QMainWindow``, so a test can drive "load a real PNG" / "decode fails" /
"clipboard empty" end-to-end and assert the session and the remembered directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sticker_creator.session import StickerSession
from sticker_creator.utils.clipboard import ClipboardManager
from sticker_creator.utils.file_io import ImageLoader
from sticker_creator.utils.settings import Keys, get_settings


@dataclass(frozen=True)
class LoadOutcome:
    """The result of a load attempt, for the window to render.

    * ``ok`` — the image reached the session.
    * ``failed_path`` — set when a *file* decode failed; the window warns with
      it. ``None`` for a clipboard miss (a softer, status-bar message).
    """

    ok: bool
    failed_path: str | None = None


class ImageLoadService:
    """Decode an image from a path or the clipboard and push it to the session.

    Owns the ingress policy (decode, persist the source directory, set the
    session image) that used to be inline in the window's open/paste/drop slots.
    """

    def __init__(
        self,
        session: StickerSession,
        loader: ImageLoader | None = None,
        clipboard: ClipboardManager | None = None,
    ) -> None:
        self._session = session
        self._loader = loader or ImageLoader()
        self._clipboard = clipboard or ClipboardManager()

    def load_from_path(self, file_path: str) -> LoadOutcome:
        """Decode *file_path* into the session, or report the failed path.

        On success the source directory is remembered as the next open dir.
        """
        image = self._loader.load(file_path)
        if image is None:
            return LoadOutcome(ok=False, failed_path=file_path)
        get_settings().setValue(Keys.LAST_OPEN_DIR, str(Path(file_path).parent))
        self._session.set_image(image, path=file_path)
        return LoadOutcome(ok=True)

    def load_from_clipboard(self) -> LoadOutcome:
        """Paste the clipboard image into the session, or report the miss."""
        image = self._clipboard.paste_image()
        if image is None:
            return LoadOutcome(ok=False)
        self._session.set_image(image, path=None)
        return LoadOutcome(ok=True)
