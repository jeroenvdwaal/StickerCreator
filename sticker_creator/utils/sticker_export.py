"""Sticker export — the one place that knows how each target is written.

A finished sticker can be exported to several targets, and each target carries
its own *policy*: which transform runs first, which encoder, at what quality.
That policy used to be a chain of ``if`` branches inside ``MainWindow``'s save
slot — and, worse, a *second* copy of the WhatsApp half lived in
:mod:`sticker_creator.utils.clipboard`, free to drift out of sync. Here it is
one small table, :data:`_PROFILES`, and that table is the single source of
truth: changing the WhatsApp size or quality is a one-line edit there, and both
the file-save path and the clipboard path pick it up.

* :data:`ExportFormat.PNG` — lossless, no resize.
* :data:`ExportFormat.WEBP` — WebP at near-lossless quality, no resize.
* :data:`ExportFormat.WHATSAPP_WEBP` — fit onto a 512×512 canvas first, then
  WebP at the smaller quality WhatsApp/Telegram expect.

This module also owns each target's *identity* — not just how it is written but
how it is offered and recognised. The dialog filter string used to be hand-built
in ``MainWindow``'s save slot, which then string-sniffed the chosen filter back
into a format ("WhatsApp Sticker" substring, else ``.webp``, else PNG). That put
the same target's name in two places, free to drift, and made the window the
arbiter of a mapping it had no business knowing. :func:`save_dialog_filter` is
now the single source for the filter string, and :func:`resolve_format` reverses
it; both read the per-target :attr:`ExportFormat.filter_label`, so a relabel is a
one-line edit here and the round-trip stays consistent by construction.

The window's job shrinks to: ask for the filter string, run the dialog, hand the
(selected filter, path) pair back, and receive an :class:`ExportFormat`.
:func:`export_sticker` (write a file) and :func:`encode_sticker` (encode to
bytes, used by the clipboard) own everything after that. The write side is pure
I/O over numpy + :class:`ImageSaver` — no Qt — so the policy is testable without
a dialog or an event loop: assert that each format lands the right bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from sticker_creator.utils.file_io import ImageSaver
from sticker_creator.utils.sticker_resize import resize_to_512


def _identity(sticker: np.ndarray) -> np.ndarray:
    """Resize step for targets that keep the sticker's native dimensions."""
    return sticker


class ExportFormat(Enum):
    """A sticker export target, identity and all.

    Each member carries the label the file dialog shows for it (the same string
    the dialog hands back as the *selected filter*), so that label lives in one
    place: :func:`save_dialog_filter` builds the filter from these, and
    :func:`resolve_format` recognises a chosen filter against them.
    """

    PNG = "PNG Image (*.png)"
    WEBP = "WebP Image (*.webp)"
    WHATSAPP_WEBP = "WhatsApp Sticker — 512×512 WebP (*.webp)"

    @property
    def filter_label(self) -> str:
        """The dialog-facing label for this target (also its enum value)."""
        return self.value


# The extra "match anything" entry every save dialog should end with; not a real
# export target, so it has no profile and resolve_format never returns it.
_ALL_FILES_LABEL = "All Files (*)"

# The order the dialog presents targets in (PNG first = the default suffix).
_DIALOG_ORDER: tuple[ExportFormat, ...] = (
    ExportFormat.PNG,
    ExportFormat.WEBP,
    ExportFormat.WHATSAPP_WEBP,
)


def save_dialog_filter() -> str:
    """The ``;;``-joined filter string for a sticker save dialog.

    Single source for the dialog's filter argument: the per-target
    :attr:`ExportFormat.filter_label`\\ s in :data:`_DIALOG_ORDER`, followed by
    the trailing "All Files (*)" entry.
    """
    labels = [fmt.filter_label for fmt in _DIALOG_ORDER]
    labels.append(_ALL_FILES_LABEL)
    return ";;".join(labels)


def resolve_format(selected_filter: str, path: str | Path) -> ExportFormat:
    """Map a dialog choice (its *selected_filter* and *path*) to a format.

    Reverses :func:`save_dialog_filter` with the same precedence the window's
    old ``if`` chain used: the WhatsApp filter wins first (so picking it forces
    WHATSAPP_WEBP regardless of suffix); failing that, a ``.webp`` suffix means
    WEBP; otherwise PNG. The plain PNG and WebP filters are *not* matched by
    label — exactly as before, they fall through to the suffix test, so saving
    "foo.png" under the WebP filter still yields PNG. Matching the WhatsApp
    target by its whole :attr:`~ExportFormat.filter_label` rather than sniffing a
    substring means relabelling it can't silently break the mapping.
    """
    if selected_filter == ExportFormat.WHATSAPP_WEBP.filter_label:
        return ExportFormat.WHATSAPP_WEBP
    if Path(path).suffix.lower() == ".webp":
        return ExportFormat.WEBP
    return ExportFormat.PNG


@dataclass(frozen=True)
class _Encoder:
    """How one image codec writes bytes — the codec half of a profile, as data.

    Both callables already bake in their quality, so the export functions never
    have to know whether a codec is lossy (WebP, carries ``quality``) or
    lossless (PNG, takes none): they just call ``to_path`` / ``to_bytes``.
    Adding a codec is a new ``_Encoder``; adding a format is one ``_PROFILES``
    row — neither touches :func:`export_sticker` or :func:`encode_sticker`.
    """

    to_path: Callable[[np.ndarray, str | Path], bool]
    to_bytes: Callable[[np.ndarray], bytes | None]


def _png_encoder() -> _Encoder:
    """Lossless PNG — no quality knob."""
    return _Encoder(to_path=ImageSaver.save_png, to_bytes=ImageSaver.save_png_bytes)


def _webp_encoder(quality: int) -> _Encoder:
    """WebP at a fixed *quality*, pre-bound so callers stay quality-agnostic."""
    return _Encoder(
        to_path=lambda img, path: ImageSaver.save_webp(img, path, quality=quality),
        to_bytes=lambda img: ImageSaver.save_webp_bytes(img, quality=quality),
    )


@dataclass(frozen=True)
class ExportProfile:
    """The policy for one export target, as data rather than ``if`` branches.

    * ``resize`` runs first (e.g. fit onto WhatsApp's 512×512 canvas), or is
      :func:`_identity` to keep native dimensions.
    * ``encoder`` is the :class:`_Encoder` that turns the prepared sticker into
      a file or bytes; it already carries any quality setting.
    """

    resize: Callable[[np.ndarray], np.ndarray]
    encoder: _Encoder


# ── The single source of truth for "how each target is written" ──────────────
# WhatsApp/Telegram stickers are a small 512×512 WebP; the desktop formats stay
# crisp at native size. Changing a target's spec is a one-line edit here.
_PROFILES: dict[ExportFormat, ExportProfile] = {
    ExportFormat.PNG: ExportProfile(resize=_identity, encoder=_png_encoder()),
    ExportFormat.WEBP: ExportProfile(
        resize=_identity, encoder=_webp_encoder(quality=100)
    ),
    ExportFormat.WHATSAPP_WEBP: ExportProfile(
        resize=resize_to_512, encoder=_webp_encoder(quality=80)
    ),
}


def profile_for(fmt: ExportFormat) -> ExportProfile:
    """Return the :class:`ExportProfile` policy for *fmt*."""
    return _PROFILES[fmt]


def export_sticker(
    sticker: np.ndarray, file_path: str | Path, fmt: ExportFormat
) -> bool:
    """Write *sticker* to *file_path* under the policy for *fmt*.

    Returns ``True`` on success (mirrors :class:`ImageSaver`'s contract).
    """
    profile = _PROFILES[fmt]
    prepared = profile.resize(sticker)
    return profile.encoder.to_path(prepared, file_path)


def encode_sticker(sticker: np.ndarray, fmt: ExportFormat) -> bytes | None:
    """Encode *sticker* to bytes under the policy for *fmt*.

    Same table as :func:`export_sticker`, but yields the encoded bytes instead
    of writing a file — this is the spec the clipboard's WhatsApp copy reuses,
    so its resize + quality cannot drift from the file-save path. Returns
    ``None`` on failure (mirrors :class:`ImageSaver`'s ``*_bytes`` contract).
    """
    profile = _PROFILES[fmt]
    prepared = profile.resize(sticker)
    return profile.encoder.to_bytes(prepared)
