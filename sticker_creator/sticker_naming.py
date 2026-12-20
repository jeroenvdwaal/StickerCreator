"""Default export filenames — the one place that names a saved sticker.

The save slot used to build the dialog's default filename inline: sanitise the
balloon text, stem the source image path, glue ``_sticker.png`` on the end. That
string-shaping is pure (no Qt, no dialog), so it lives here where it can be
exercised directly — given a source path and the balloon text, assert the name —
instead of only being reachable through a ``QFileDialog`` on a ``QMainWindow``.

The window's save slot shrinks to: ask :func:`default_export_filename` for the
suggested name, run the dialog with it, and hand the result to
:mod:`sticker_creator.utils.sticker_export`.
"""

from __future__ import annotations

import re
from pathlib import Path

_MAX_SLUG_LEN = 40


def _sanitize_for_filename(text: str, max_len: int = _MAX_SLUG_LEN) -> str:
    """Reduce arbitrary text to a safe filename fragment.

    Keeps alphanumerics, spaces, hyphens, underscores; collapses runs to
    single underscore; strips leading/trailing separators.
    """
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    cleaned = re.sub(r"[\s_-]+", "_", cleaned).strip("_")
    return cleaned[:max_len]


def default_export_filename(image_path: str | None, balloon_text: str) -> str:
    """Suggest a save filename for a sticker derived from *image_path*.

    The stem of the source image (or ``"sticker"`` when pasted, with no path)
    is glued to a sanitised slug of *balloon_text*, when there is one, and the
    ``_sticker.png`` suffix — the same shape the save slot built inline.
    """
    base = Path(image_path).stem if image_path else "sticker"
    slug = _sanitize_for_filename(balloon_text)
    if slug:
        return f"{base}_{slug}_sticker.png"
    return f"{base}_sticker.png"
