"""Tests for sticker_export — the per-target export policy.

Pure I/O over numpy; no Qt, no dialog. Each format is asserted to land a file
of the right kind and (for WhatsApp) the right canvas size, so the policy
"WhatsApp = 512×512 WebP" is pinned independent of the UI that selects it.
"""

import io

import numpy as np
import pytest
from PIL import Image

from sticker_creator.utils.sticker_export import (
    ExportFormat,
    encode_sticker,
    export_sticker,
    profile_for,
    resolve_format,
    save_dialog_filter,
)
from sticker_creator.utils.sticker_resize import resize_to_512


def _format_of(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as img:
        return img.format


@pytest.fixture
def sticker() -> np.ndarray:
    rgba = np.zeros((120, 80, 4), dtype=np.uint8)
    rgba[20:100, 20:60] = [200, 30, 30, 255]
    return rgba


def test_whatsapp_profile_is_512_webp_q80(sticker):
    # The single source of truth, pinned as data: changing the WhatsApp spec
    # must be a deliberate one-line edit to _PROFILES, caught here.
    profile = profile_for(ExportFormat.WHATSAPP_WEBP)
    canvas = profile.resize(np.zeros((120, 80, 4), dtype=np.uint8))
    assert canvas.shape == (512, 512, 4)         # the 512×512 WhatsApp canvas
    by_encoder = profile.encoder.to_bytes(profile.resize(sticker))
    assert by_encoder == encode_sticker(sticker, ExportFormat.WHATSAPP_WEBP)
    # q80 (lossy) must be strictly smaller than the q100 WebP of the same canvas.
    q100 = profile_for(ExportFormat.WEBP).encoder.to_bytes(resize_to_512(sticker))
    assert len(by_encoder) < len(q100)


def test_desktop_profiles_keep_native_size_and_quality(sticker):
    sample = np.zeros((120, 80, 4), dtype=np.uint8)
    png = profile_for(ExportFormat.PNG)
    webp = profile_for(ExportFormat.WEBP)
    assert png.resize(sample).shape == (120, 80, 4)   # no resize
    assert webp.resize(sample).shape == (120, 80, 4)   # no resize
    # The codec each profile carries lands the right file kind, quality and all.
    assert _format_of(png.encoder.to_bytes(sticker)) == "PNG"
    assert _format_of(webp.encoder.to_bytes(sticker)) == "WEBP"


def test_encode_sticker_matches_export_bytes(tmp_path, sticker):
    # encode_sticker() and export_sticker() share _PROFILES, so the bytes the
    # clipboard advertises are byte-identical to the file the user would save.
    path = tmp_path / "out.webp"
    assert export_sticker(sticker, path, ExportFormat.WHATSAPP_WEBP) is True
    by_hand = encode_sticker(sticker, ExportFormat.WHATSAPP_WEBP)
    assert by_hand is not None
    assert by_hand == path.read_bytes()


def test_png_writes_lossless_png(tmp_path, sticker):
    path = tmp_path / "out.png"
    assert export_sticker(sticker, path, ExportFormat.PNG) is True
    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.size == (80, 120)        # unchanged dimensions
        assert img.mode == "RGBA"


def test_webp_writes_webp_unresized(tmp_path, sticker):
    path = tmp_path / "out.webp"
    assert export_sticker(sticker, path, ExportFormat.WEBP) is True
    with Image.open(path) as img:
        assert img.format == "WEBP"
        assert img.size == (80, 120)        # no resize for plain WebP


def test_whatsapp_resizes_to_512_webp(tmp_path, sticker):
    path = tmp_path / "out.webp"
    assert export_sticker(sticker, path, ExportFormat.WHATSAPP_WEBP) is True
    with Image.open(path) as img:
        assert img.format == "WEBP"
        assert img.size == (512, 512)       # the WhatsApp policy: fixed canvas


def test_failure_returns_false(sticker):
    # A non-RGBA array makes ImageSaver fail; the policy propagates that.
    rgb = sticker[:, :, :3]
    assert export_sticker(rgb, "/nonexistent/dir/out.png", ExportFormat.PNG) is False


# ── Target identity: the dialog filter string and its reverse ────────────────


def test_save_dialog_filter_lists_all_targets_and_all_files():
    # The single source for the dialog's filter argument: every target's label
    # plus the trailing All Files entry, ";;"-joined.
    parts = save_dialog_filter().split(";;")
    assert parts == [
        ExportFormat.PNG.filter_label,
        ExportFormat.WEBP.filter_label,
        ExportFormat.WHATSAPP_WEBP.filter_label,
        "All Files (*)",
    ]


def test_resolve_whatsapp_filter_wins_over_suffix():
    # Picking the WhatsApp filter forces WHATSAPP_WEBP regardless of the path's
    # suffix — the first branch of the old if-chain.
    label = ExportFormat.WHATSAPP_WEBP.filter_label
    assert resolve_format(label, "out.webp") is ExportFormat.WHATSAPP_WEBP
    assert resolve_format(label, "out.png") is ExportFormat.WHATSAPP_WEBP
    assert resolve_format(label, "out") is ExportFormat.WHATSAPP_WEBP


def test_resolve_webp_filter_with_webp_path():
    assert (
        resolve_format(ExportFormat.WEBP.filter_label, "out.webp")
        is ExportFormat.WEBP
    )


def test_resolve_png_filter_with_png_path():
    assert (
        resolve_format(ExportFormat.PNG.filter_label, "out.png")
        is ExportFormat.PNG
    )


def test_resolve_webp_filter_with_png_path_follows_suffix():
    # The plain filters aren't matched by label; "foo.png" stays PNG even under
    # the WebP filter, exactly as the old suffix-only branch did.
    assert (
        resolve_format(ExportFormat.WEBP.filter_label, "out.png")
        is ExportFormat.PNG
    )


def test_resolve_empty_filter_falls_back_to_suffix():
    assert resolve_format("", "out.webp") is ExportFormat.WEBP
    assert resolve_format("", "out.png") is ExportFormat.PNG
    assert resolve_format("", "out.gif") is ExportFormat.PNG
    assert resolve_format("", "out") is ExportFormat.PNG
