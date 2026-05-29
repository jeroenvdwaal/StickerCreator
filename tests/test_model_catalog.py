"""Tests for the Model Catalog — the single source of truth for model
identity + active-model state.

The catalog is a ``QObject`` with signals but owns no thread and no widgets, so
it is driven headless here: a dict-backed ``app_settings`` double stands in for
QSettings (mirroring ``test_segmenter_engine.py``), and a real
:class:`ModelRegistry` over a ``tmp_path`` provides the on-disk facts. No torch,
no checkpoints beyond size-guard placeholder files.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_qt

from sticker_creator.segmentation.model_catalog import ModelCatalog, ModelInfo
from sticker_creator.segmentation.model_registry import (
    KNOWN_MODELS,
    MIN_CHECKPOINT_BYTES,
    ModelRegistry,
)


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


def _write_valid_checkpoint(path: Path) -> Path:
    """Create a file that passes the registry's size guard (sparse, fast)."""
    with open(path, "wb") as f:
        f.truncate(MIN_CHECKPOINT_BYTES + 1)
    return path


@pytest.fixture
def catalog(model_dir, fake_settings) -> ModelCatalog:
    return ModelCatalog(ModelRegistry(model_dir))


class TestModelListing:
    def test_lists_all_known_models_smallest_first(self, catalog):
        names = [m.name for m in catalog.models()]
        assert names == KNOWN_MODELS

    def test_carries_friendly_label_and_description(self, catalog):
        by_name = {m.name: m for m in catalog.models()}
        tiny = by_name["sam2.1_hiera_tiny"]
        assert tiny.label == "Tiny"
        assert "Fastest" in tiny.description
        assert tiny.size.startswith("~")

    def test_reflects_download_status_and_path(self, model_dir, catalog):
        ckpt = _write_valid_checkpoint(model_dir / "sam2.1_hiera_tiny.pt")
        by_name = {m.name: m for m in catalog.models()}
        assert by_name["sam2.1_hiera_tiny"].is_downloaded
        assert by_name["sam2.1_hiera_tiny"].path == ckpt
        assert not by_name["sam2.1_hiera_large"].is_downloaded
        assert by_name["sam2.1_hiera_large"].path is None

    def test_marks_active_model(self, catalog, fake_settings):
        fake_settings["active_model"] = "sam2.1_hiera_small"
        by_name = {m.name: m for m in catalog.models()}
        assert by_name["sam2.1_hiera_small"].is_active
        assert not by_name["sam2.1_hiera_tiny"].is_active

    def test_models_are_immutable(self, catalog):
        info = catalog.models()[0]
        assert isinstance(info, ModelInfo)
        with pytest.raises((AttributeError, Exception)):
            info.name = "tampered"  # type: ignore[misc]

    def test_label_for_falls_back_to_name(self, catalog):
        assert catalog.label_for("sam2.1_hiera_base_plus") == "Base+"
        assert catalog.label_for("mystery") == "mystery"


class TestActiveModel:
    def test_set_active_persists_and_emits(self, qtbot, catalog, fake_settings):
        with qtbot.waitSignal(catalog.active_model_changed, timeout=1000) as blk:
            catalog.set_active_model("sam2.1_hiera_tiny")
        assert blk.args == ["sam2.1_hiera_tiny"]
        assert catalog.active_model_name == "sam2.1_hiera_tiny"
        assert fake_settings["active_model"] == "sam2.1_hiera_tiny"

    def test_set_active_to_current_is_noop(self, qtbot, catalog, fake_settings):
        fake_settings["active_model"] = "sam2.1_hiera_tiny"
        received: list = []
        catalog.active_model_changed.connect(received.append)
        catalog.set_active_model("sam2.1_hiera_tiny")
        assert received == []

    def test_clear_active_emits_none(self, qtbot, catalog, fake_settings):
        fake_settings["active_model"] = "sam2.1_hiera_tiny"
        with qtbot.waitSignal(catalog.active_model_changed, timeout=1000) as blk:
            catalog.clear_active_model()
        assert blk.args == [None]
        assert "active_model" not in fake_settings

    def test_clear_when_none_is_noop(self, qtbot, catalog, fake_settings):
        received: list = []
        catalog.active_model_changed.connect(received.append)
        catalog.clear_active_model()
        assert received == []


class TestDeleteModel:
    def test_delete_unlinks_and_emits_models_changed(
        self, qtbot, model_dir, catalog, fake_settings
    ):
        _write_valid_checkpoint(model_dir / "sam2.1_hiera_tiny.pt")
        with qtbot.waitSignal(catalog.models_changed, timeout=1000):
            assert catalog.delete_model("sam2.1_hiera_tiny") is True
        assert not (model_dir / "sam2.1_hiera_tiny.pt").exists()

    def test_delete_active_clears_active_selection(
        self, model_dir, catalog, fake_settings
    ):
        _write_valid_checkpoint(model_dir / "sam2.1_hiera_tiny.pt")
        fake_settings["active_model"] = "sam2.1_hiera_tiny"
        assert catalog.delete_model("sam2.1_hiera_tiny") is True
        assert "active_model" not in fake_settings
        assert catalog.active_model_name is None

    def test_delete_missing_returns_false(self, catalog, fake_settings):
        assert catalog.delete_model("sam2.1_hiera_large") is False

    def test_notify_downloaded_emits(self, qtbot, catalog):
        with qtbot.waitSignal(catalog.models_changed, timeout=1000):
            catalog.notify_downloaded()
