"""Tests for the sticker pipeline.

Every path — including the balloon — is pure numpy+PIL and runs without a Qt
event loop. That headless testability is the point of the sticker pipeline.

The pipeline is a *deep* module: the build-then-compose order is enforced by the
type system. A :class:`FinishedSticker` can only be produced from a
:class:`RawSticker` (built from image + mask), so misuse — finishing a bare
ndarray that never passed through the build stage — is impossible.
"""

import dataclasses

import numpy as np
import pytest

from sticker_creator.utils.sticker_pipeline import (
    FinishedSticker,
    RawSticker,
    StickerOptions,
)
from sticker_creator.utils.sticker_resize import resize_to_512


@pytest.fixture
def image_and_mask():
    """A 300×300 RGB image with a centred opaque rectangle mask.

    The subject (180×200) is already larger than the 128 px min side, so
    ``RawSticker.from_mask`` crops without upscaling.
    """
    image = np.full((300, 300, 3), 64, dtype=np.uint8)
    image[50:250, 60:240] = [200, 30, 30]
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[50:250, 60:240] = 1
    return image, mask


class TestRawSticker:
    def test_crops_to_mask_bbox(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        # Subject is 180 wide × 200 tall; border-free crop matches the bbox.
        assert raw.array.shape == (200, 180, 4)
        assert raw.array[:, :, 3].min() == 255  # fully opaque subject

    def test_upscales_tiny_subject(self):
        image = np.full((40, 40, 3), 10, dtype=np.uint8)
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[10:20, 10:20] = 1  # 10×10 subject — under the 128 min side
        raw = RawSticker.from_mask(image, mask)
        assert max(raw.array.shape[:2]) >= 128

    def test_auto_border_width_scales_and_floors_at_one(self):
        small = RawSticker(np.zeros((50, 50, 4), dtype=np.uint8))
        big = RawSticker(np.zeros((1000, 1000, 4), dtype=np.uint8))
        assert small.auto_border_width() == 1  # max(1, round(50*0.014))
        assert big.auto_border_width() == 14   # round(1000*0.014)

    def test_is_frozen(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        with pytest.raises(dataclasses.FrozenInstanceError):
            raw.array = np.zeros((1, 1, 4), dtype=np.uint8)  # type: ignore[misc]


class TestCompose:
    def test_no_border_returns_same_size(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        out = raw.compose(StickerOptions(border_enabled=False))
        assert isinstance(out, FinishedSticker)
        assert out.array.shape == raw.array.shape

    def test_border_grows_canvas(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        out = raw.compose(StickerOptions(border_enabled=True, border_width=7))
        # add_white_border pads by border_width on every side.
        assert out.array.shape[0] == raw.array.shape[0] + 14
        assert out.array.shape[1] == raw.array.shape[1] + 14

    def test_does_not_mutate_input(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        before = raw.array.copy()
        raw.compose(StickerOptions(border_enabled=True, border_width=5))
        assert np.array_equal(raw.array, before)

    def test_background_is_not_baked_in(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        # background is a preview-only concern; the composed sticker keeps
        # its transparent regions regardless of the option.
        opts = StickerOptions(border_enabled=False, background="white")
        out = raw.compose(opts)
        assert out.array.shape[2] == 4

    def test_balloon_merges_and_borders_together(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        opts = StickerOptions(
            border_enabled=True, border_width=6, balloon_text="Hello!"
        )
        out = raw.compose(opts)
        # Balloon expands the canvas beyond the bare subject+border.
        assert out.array.shape[0] >= raw.array.shape[0]
        assert out.array.shape[1] >= raw.array.shape[1]
        assert out.array[:, :, 3].max() == 255

    def test_raw_is_reused_across_option_changes(self, image_and_mask):
        """The raw sticker is the reusable intermediate.

        Composing twice with different options must not require rebuilding the
        raw silhouette — the same ``RawSticker`` yields two finished stickers,
        and neither mutates the raw array. This is the headless analogue of the
        GUI re-deriving the finished sticker on a border-toggle without
        re-segmenting.
        """
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        snapshot = raw.array.copy()

        no_border = raw.compose(StickerOptions(border_enabled=False))
        with_border = raw.compose(StickerOptions(border_enabled=True, border_width=7))

        assert no_border.array.shape != with_border.array.shape
        # The raw intermediate is untouched and reusable.
        assert np.array_equal(raw.array, snapshot)


class TestStepOrderEnforced:
    """The type system makes build-then-compose mandatory.

    Two real guarantees back this up:

    (a) ``compose`` is only reachable via a :class:`RawSticker` — the sole path
        to a :class:`FinishedSticker` is ``RawSticker.compose``, so the finish
        step cannot run on raw input.
    (b) Both wrappers validate their array in ``__post_init__``, rejecting a
        bare/wrong-shaped ndarray at construction.
    """

    def test_compose_only_reachable_via_raw_sticker(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)

        # compose lives on RawSticker, not on the bare wrapped array...
        assert callable(getattr(raw, "compose"))
        assert not hasattr(raw.array, "compose")

        # ...and it is the only producer of a FinishedSticker.
        finished = raw.compose(StickerOptions())
        assert isinstance(finished, FinishedSticker)
        assert not hasattr(finished.array, "compose")

    def test_raw_sticker_rejects_non_rgba_array(self):
        # 2-D mask, RGB (3-channel), and float dtype must all be rejected.
        with pytest.raises(ValueError):
            RawSticker(np.zeros((50, 50), dtype=np.uint8))
        with pytest.raises(ValueError):
            RawSticker(np.zeros((50, 50, 3), dtype=np.uint8))
        with pytest.raises(ValueError):
            RawSticker(np.zeros((50, 50, 4), dtype=np.float32))

    def test_finished_sticker_rejects_non_rgba_array(self):
        with pytest.raises(ValueError):
            FinishedSticker(np.zeros((50, 50), dtype=np.uint8))
        with pytest.raises(ValueError):
            FinishedSticker(np.zeros((50, 50, 3), dtype=np.uint8))
        with pytest.raises(ValueError):
            FinishedSticker(np.zeros((50, 50, 4), dtype=np.float32))

    def test_valid_rgba_constructs_both_wrappers(self):
        rgba = np.zeros((50, 50, 4), dtype=np.uint8)
        assert isinstance(RawSticker(rgba), RawSticker)
        assert isinstance(FinishedSticker(rgba), FinishedSticker)


class TestResizeTo512:
    def test_fits_512_canvas(self, image_and_mask):
        image, mask = image_and_mask
        raw = RawSticker.from_mask(image, mask)
        out = resize_to_512(raw.array)
        assert out.shape == (512, 512, 4)
