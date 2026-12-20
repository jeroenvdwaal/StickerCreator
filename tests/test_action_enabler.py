"""Tests for ActionEnabler — the (has_points, has_sticker) → enabled rule.

No Qt: a tiny stub stands in for each QAction, recording its last setEnabled
value. The rule is undo/clear follow the points, save/copy follow the sticker.
"""

from sticker_creator.action_enabler import ActionEnabler


class FakeAction:
    """A stand-in for QAction that only records its enabled state."""

    def __init__(self) -> None:
        self.enabled: bool | None = None

    def setEnabled(self, enabled: bool) -> None:
        self.enabled = enabled


def _enabler():
    actions = {n: FakeAction() for n in ("undo", "clear", "save", "copy")}
    enabler = ActionEnabler(**actions)
    return enabler, actions


def test_no_points_no_sticker_disables_all():
    enabler, a = _enabler()
    enabler.apply(False, False)
    assert [a[n].enabled for n in ("undo", "clear", "save", "copy")] == [
        False, False, False, False
    ]


def test_points_enable_undo_and_clear_only():
    enabler, a = _enabler()
    enabler.apply(True, False)
    assert (a["undo"].enabled, a["clear"].enabled) == (True, True)
    assert (a["save"].enabled, a["copy"].enabled) == (False, False)


def test_sticker_enables_save_and_copy():
    enabler, a = _enabler()
    enabler.apply(True, True)
    assert all(a[n].enabled for n in ("undo", "clear", "save", "copy"))
