"""The sticker pipeline: image + mask → finished sticker.

This is the single place that knows *how a sticker is built* — the order of the
steps and the rules between them. The order is no longer merely documented: it
is enforced by the type system. A sticker passes through two distinct states,
and each state is a distinct type, so a later step cannot run on raw input:

1. :class:`RawSticker` — the border-free RGBA silhouette, composed from image +
   mask, cropped to the mask bbox, and upscaled if the subject is tiny. Built
   once per mask via :meth:`RawSticker.from_mask`; it is the reusable
   intermediate (border/balloon options change without re-segmenting).
2. :class:`FinishedSticker` — the saved/copied result: the balloon merged into
   the silhouette *first* (so a single white border later wraps subject and
   balloon together), then the border. Produced *only* by
   :meth:`RawSticker.compose`, so there is no way to ask for a finished sticker
   without first holding a raw one.

Both wrap a plain ``ndarray`` (``.array``) and are frozen, so a finished
sticker is never mistaken for a raw one (and neither is interchangeable with a
bare ndarray a caller might pass by accident).

Export-time resizing (the 512×512 WhatsApp canvas) belongs to the export policy
in :mod:`sticker_creator.utils.sticker_export`, not here; callers that need it
use :func:`sticker_creator.utils.sticker_resize.resize_to_512` directly.

Preview background flattening stays in :mod:`sticker_creator.utils.sticker_border`
(``apply_background``) because it is a display concern, not part of the saved
sticker. Every step here is pure numpy/PIL — no Qt, no widgets — so the whole
pipeline (balloon included) is exercisable headless, without a running event
loop, and the GUI, the clipboard, and the help-image script all drive the same
code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sticker_creator.utils.balloon_renderer import STYLE_AUTO, render_balloon
from sticker_creator.utils.sticker_border import (
    BACKGROUND_TRANSPARENT,
    add_white_border,
    compose_cropped_rgba,
)
from sticker_creator.utils.sticker_resize import ensure_min_size

# Border thickness as a fraction of the raw sticker's shorter side.
_BORDER_WIDTH_RATIO = 0.014
_MIN_RAW_SIDE = 128


def _require_rgba(array: np.ndarray) -> None:
    """Reject anything that is not an H×W×4 uint8 RGBA array."""
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != 3
        or array.shape[2] != 4
        or array.dtype != np.uint8
    ):
        raise ValueError(
            "expected an H×W×4 uint8 RGBA array, got "
            f"{type(array).__name__}"
            + (
                f" with shape {array.shape} dtype {array.dtype}"
                if isinstance(array, np.ndarray)
                else ""
            )
        )


@dataclass
class StickerOptions:
    """Everything the user controls about how the sticker is composed.

    ``background`` is a *preview* concern only — :meth:`RawSticker.compose`
    never flattens onto it; callers apply it for display via
    :func:`sticker_creator.utils.sticker_border.apply_background`.
    """

    border_enabled: bool = True
    border_width: int = 7
    balloon_text: str = ""
    balloon_style: str = STYLE_AUTO
    background: str = BACKGROUND_TRANSPARENT


@dataclass(frozen=True)
class RawSticker:
    """The border-free RGBA silhouette — the reusable compose intermediate.

    Construct via :meth:`from_mask`. The guarantee the type carries: ``compose``
    is only reachable as a method on a ``RawSticker``, and the wrapper validates
    (via :meth:`__post_init__`) that it holds an H×W×4 uint8 RGBA array — so the
    finish step cannot run on a bare or wrong-shaped ndarray.
    """

    array: np.ndarray

    def __post_init__(self) -> None:
        _require_rgba(self.array)

    @classmethod
    def from_mask(
        cls, image: np.ndarray, mask: np.ndarray, min_side: int = _MIN_RAW_SIDE
    ) -> "RawSticker":
        """Compose the cut-out from *image* + *mask*, then upscale if tiny."""
        rgba = compose_cropped_rgba(image, mask)
        return cls(ensure_min_size(rgba, min_side=min_side))

    def auto_border_width(self) -> int:
        """Default border thickness (px) for a raw sticker of this size."""
        h, w = self.array.shape[:2]
        return max(1, round(min(w, h) * _BORDER_WIDTH_RATIO))

    def compose(self, options: StickerOptions) -> "FinishedSticker":
        """Balloon-then-border this silhouette into the finished sticker.

        Order is fixed: the balloon merges into the silhouette before the
        border, so one continuous white border wraps subject and balloon
        together. The returned array carries no preview background.
        """
        rgba = self.array
        if options.balloon_text.strip():
            rgba = render_balloon(rgba, options.balloon_text, options.balloon_style)
        else:
            rgba = rgba.copy()

        if options.border_enabled:
            rgba = add_white_border(rgba, border_width=options.border_width)

        return FinishedSticker(rgba)


@dataclass(frozen=True)
class FinishedSticker:
    """The composed sticker — what gets saved/copied (no preview background).

    The guarantee the type carries: ``compose`` is only reachable as a method on
    a :class:`RawSticker`, and this wrapper validates (via :meth:`__post_init__`)
    that it holds an H×W×4 uint8 RGBA array. That keeps the build-then-compose
    order meaningful — a finished sticker always came through a raw one and is
    always a valid RGBA image.
    """

    array: np.ndarray

    def __post_init__(self) -> None:
        _require_rgba(self.array)
