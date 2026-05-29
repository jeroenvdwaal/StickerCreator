"""Tests for the Model Installer — headless download orchestration.

These drive the install loop that used to be trapped inside the
``ModelManager`` dialog (the in-flight set, the concurrency cap, the catalog
book-keeping) with no dialog and no event loop. The network download worker and
the real ``QThread`` runner are both injected as fakes: a ``FakeDownloader``
that emits ``progress`` / ``finished`` / ``error`` on demand, and a synchronous
``InlineRunner`` that calls the worker's ``run()`` inline. A real
:class:`ModelRegistry` over a ``tmp_path`` plus a dict-backed settings double
(mirroring ``test_model_catalog.py``) stand in for the on-disk + persisted
state, so no torch, no checkpoints, and no network are touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest
from PySide6.QtCore import QObject, Signal

pytestmark = pytest.mark.requires_qt

from sticker_creator.segmentation.model_catalog import ModelCatalog
from sticker_creator.segmentation.model_installer import (
    MAX_CONCURRENT_DOWNLOADS,
    ModelInstaller,
)
from sticker_creator.segmentation.model_registry import (
    MIN_CHECKPOINT_BYTES,
    ModelRegistry,
)


# ── Test doubles ────────────────────────────────────────────────────────────


class FakeDownloader(QObject):
    """A ModelDownloader stand-in: emits its signals only when told to.

    Records construction so a test can drive the matching download to
    completion, failure, or cancellation without any network or thread.
    """

    progress = Signal(int)
    finished = Signal(object)
    error = Signal(str)

    instances: dict[str, "FakeDownloader"] = {}

    def __init__(self, model_name: str, parent: QObject | None = None):
        super().__init__(parent)
        self.model_name = model_name
        self.ran = False
        self.aborted = False
        FakeDownloader.instances[model_name] = self

    def run(self) -> None:
        # Intentionally inert: the test decides when to emit a terminal signal,
        # so a "started" download stays in flight until then.
        self.ran = True

    def abort(self) -> None:
        self.aborted = True


class InlineRunner:
    """A WorkerThread stand-in that runs the worker synchronously, no thread."""

    def __init__(self, worker: QObject):
        self._worker = worker
        self.stopped = False

    def start(self, on_started: Callable[[], None] | None = None) -> None:
        if on_started is not None:
            on_started()

    def stop(self, timeout_ms: int = 2000) -> None:
        self.stopped = True


# ── Fixtures ──────────────────────────────────────────────────────────────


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


@pytest.fixture
def installer(catalog) -> ModelInstaller:
    FakeDownloader.instances = {}
    return ModelInstaller(
        catalog,
        downloader_factory=FakeDownloader,
        runner_factory=InlineRunner,
    )


def _write_valid_checkpoint(path: Path) -> Path:
    with open(path, "wb") as f:
        f.truncate(MIN_CHECKPOINT_BYTES + 1)
    return path


# ── Concurrency cap ────────────────────────────────────────────────────────


class TestConcurrencyCap:
    def test_starting_a_download_tracks_it_in_flight(self, installer):
        assert installer.start_download("sam2.1_hiera_tiny") is True
        assert installer.is_downloading("sam2.1_hiera_tiny")
        assert installer.active_download_count == 1

    def test_starting_same_model_twice_is_noop(self, installer):
        assert installer.start_download("sam2.1_hiera_tiny") is True
        assert installer.start_download("sam2.1_hiera_tiny") is False
        assert installer.active_download_count == 1

    def test_cap_blocks_the_fourth_and_emits_capacity(self, qtbot, installer):
        names = [
            "sam2.1_hiera_tiny",
            "sam2.1_hiera_small",
            "sam2.1_hiera_base_plus",
        ]
        for n in names:
            assert installer.start_download(n) is True
        assert installer.is_at_capacity
        assert installer.active_download_count == MAX_CONCURRENT_DOWNLOADS

        with qtbot.waitSignal(installer.capacity_reached, timeout=1000) as sig:
            started = installer.start_download("sam2.1_hiera_large")

        assert started is False
        assert sig.args == [MAX_CONCURRENT_DOWNLOADS]
        assert not installer.is_downloading("sam2.1_hiera_large")
        assert installer.active_download_count == MAX_CONCURRENT_DOWNLOADS


# ── Finished / failed / cancel ───────────────────────────────────────────────


class TestDownloadLifecycle:
    def test_finished_notifies_catalog_and_clears_in_flight(
        self, qtbot, installer, catalog
    ):
        models_changed: list[bool] = []
        catalog.models_changed.connect(lambda: models_changed.append(True))

        installer.start_download("sam2.1_hiera_tiny")
        dl = FakeDownloader.instances["sam2.1_hiera_tiny"]

        with qtbot.waitSignal(installer.finished, timeout=1000) as sig:
            dl.finished.emit(Path("/tmp/sam2.1_hiera_tiny.pt"))

        assert sig.args[0] == "sam2.1_hiera_tiny"
        assert models_changed == [True]  # catalog.notify_downloaded() fired
        assert not installer.is_downloading("sam2.1_hiera_tiny")
        assert installer.active_download_count == 0

    def test_cancel_removes_in_flight_and_decrements(self, installer):
        installer.start_download("sam2.1_hiera_tiny")
        dl = FakeDownloader.instances["sam2.1_hiera_tiny"]
        assert installer.active_download_count == 1

        installer.cancel_download("sam2.1_hiera_tiny")

        assert dl.aborted is True
        assert not installer.is_downloading("sam2.1_hiera_tiny")
        assert installer.active_download_count == 0

    def test_cancel_unknown_model_is_noop(self, installer):
        installer.cancel_download("sam2.1_hiera_tiny")
        assert installer.active_download_count == 0

    def test_failed_decrements_and_surfaces_message(self, qtbot, installer):
        installer.start_download("sam2.1_hiera_tiny")
        dl = FakeDownloader.instances["sam2.1_hiera_tiny"]

        with qtbot.waitSignal(installer.failed, timeout=1000) as sig:
            dl.error.emit("boom")

        assert sig.args == ["sam2.1_hiera_tiny", "boom"]
        assert not installer.is_downloading("sam2.1_hiera_tiny")
        assert installer.active_download_count == 0

    def test_progress_is_relayed_with_model_name(self, qtbot, installer):
        installer.start_download("sam2.1_hiera_tiny")
        dl = FakeDownloader.instances["sam2.1_hiera_tiny"]

        with qtbot.waitSignal(installer.progress, timeout=1000) as sig:
            dl.progress.emit(42)

        assert sig.args == ["sam2.1_hiera_tiny", 42]

    def test_capacity_frees_after_finish(self, installer):
        names = [
            "sam2.1_hiera_tiny",
            "sam2.1_hiera_small",
            "sam2.1_hiera_base_plus",
        ]
        for n in names:
            installer.start_download(n)
        assert installer.is_at_capacity

        FakeDownloader.instances["sam2.1_hiera_tiny"].finished.emit(Path("/tmp/x.pt"))

        assert not installer.is_at_capacity
        assert installer.start_download("sam2.1_hiera_large") is True


# ── Deletion ─────────────────────────────────────────────────────────────────


class TestDeletion:
    def test_delete_delegates_to_catalog(self, model_dir, installer):
        ckpt = _write_valid_checkpoint(model_dir / "sam2.1_hiera_tiny.pt")
        assert ckpt.exists()

        assert installer.delete_model("sam2.1_hiera_tiny") is True
        assert not ckpt.exists()

    def test_delete_missing_returns_false(self, installer):
        assert installer.delete_model("sam2.1_hiera_tiny") is False
