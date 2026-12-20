"""Tests for sticker_naming — the default export filename rule.

Pure string-shaping; no Qt, no dialog. These pin the name the save dialog
defaults to, given the source image path and the balloon text, independent of
the window that runs the dialog.
"""

from sticker_creator.sticker_naming import default_export_filename


def test_uses_image_stem_when_path_present():
    assert default_export_filename("/photos/cat.png", "") == "cat_sticker.png"


def test_uses_image_stem_ignoring_directory_and_suffix():
    assert default_export_filename("/a/b/My Photo.jpeg", "") == "My Photo_sticker.png"


def test_sticker_base_when_no_path():
    # A pasted image has no path; the base falls back to "sticker".
    assert default_export_filename(None, "") == "sticker_sticker.png"


def test_balloon_text_becomes_a_slug():
    assert default_export_filename("/x/cat.png", "Hello World") == (
        "cat_Hello_World_sticker.png"
    )


def test_balloon_punctuation_is_stripped_and_runs_collapsed():
    # Non word/space/hyphen chars are dropped; runs of separators collapse to "_".
    assert default_export_filename(None, "  Wow!!!  it's   great?? ") == (
        "sticker_Wow_its_great_sticker.png"
    )


def test_empty_balloon_omits_the_slug():
    assert default_export_filename("/x/dog.png", "   ") == "dog_sticker.png"


def test_slug_is_length_capped():
    long_text = "a" * 200
    name = default_export_filename(None, long_text)
    # The slug fragment between "sticker_" and "_sticker.png" is capped at 40.
    slug = name[len("sticker_"):-len("_sticker.png")]
    assert len(slug) == 40
