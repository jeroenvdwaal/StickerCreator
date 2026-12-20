"""Tests for the ModelManager dialog.

The dialog is constructed with the narrow seams it actually needs — a
:class:`ModelCatalog` for read-only model state and a ``set_active_model``
*activator* — rather than a whole ``Segmenter`` with its inference thread, so
it drives headless. A dict-backed ``app_settings`` double stands in for
QSettings (mirroring ``test_model_catalog.py``) and a real
:class:`ModelRegistry` over a ``tmp_path`` provides the on-disk facts; no torch,
no checkpoints, no thread.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.requires_qt

from sticker_creator.segmentation.model_catalog import ModelCatalog
from sticker_creator.segmentation.model_registry import ModelRegistry
from sticker_creator.widgets.model_manager import ModelManager


@pytest.fixture
def fake_settings(monkeypatch):
    """Back the active-model accessors with a dict (no real QSettings)."""
    store: dict[str, str] = {}
    import sticker_creator.segmentation.model_catalog as cat_mod

    monkeypatch.setattr(
        cat_mod.app_settings, "get_active_model",
        lambda: store.get("active_model") or None,
    )
    monkeypatch.setattr(
        cat_mod.app_settings, "set_active_model",
        lambda name: store.__setitem__("active_model", name),
    )
    monkeypatch.setattr(
        cat_mod.app_settings, "clear_active_model",
        lambda: store.pop("active_model", None),
    )
    return store


@pytest.fixture
def catalog(model_dir, fake_settings) -> ModelCatalog:
    return ModelCatalog(ModelRegistry(model_dir))


class _RecordingActivator:
    """A ``set_active_model`` seam that records its calls (no thread, no load)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def set_active_model(self, name: str) -> None:
        self.calls.append(name)


def test_constructs_with_just_catalog_and_activator(qtbot, catalog):
    # No Segmenter, no inference thread — the dialog builds from the seams alone.
    dialog = ModelManager(catalog, _RecordingActivator())
    qtbot.addWidget(dialog)
    assert dialog is not None


def test_use_routes_through_activator_not_catalog(qtbot, catalog, fake_settings):
    # Activation must go through the activator (which both persists AND reloads),
    # not the catalog alone (which would persist without ever loading the model).
    activator = _RecordingActivator()
    dialog = ModelManager(catalog, activator)
    qtbot.addWidget(dialog)

    dialog._activate("sam2.1_hiera_small")

    assert activator.calls == ["sam2.1_hiera_small"]
