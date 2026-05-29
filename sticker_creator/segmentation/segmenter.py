"""Qt adapter over the headless SAM 2 core.

The inference itself lives in :class:`sticker_creator.segmentation.sam_segmenter.SamSegmenter`
(torch + numpy, no Qt).  This module only wraps it: a ``QObject`` worker turns
the core's return values and exceptions into Qt signals and runs them in a
background :class:`WorkerThread` to keep the UI responsive, and the public
:class:`Segmenter` manages that thread and the persisted active-model name.

The compatibility patches and ``_CONFIG_MAP`` / ``_MIN_CHECKPOINT_BYTES`` logic
that the old environment requires live with the core in ``sam_segmenter.py`` and
``model_registry.py`` — not here.

Model *identity* and active-model *state* (labels, descriptions, download
status, which model is active) live in :class:`ModelCatalog`. The segmenter
owns the inference thread and exposes the catalog as :attr:`Segmenter.catalog`
so widgets query one source of truth rather than the segmenter directly.
"""

import traceback

import numpy as np

from PySide6.QtCore import QObject, Signal, Slot

from sticker_creator.utils import settings as app_settings
from sticker_creator.utils.worker_thread import WorkerThread
from sticker_creator.segmentation.engine import SegmentationEngine
from sticker_creator.segmentation.model_catalog import ModelCatalog
from sticker_creator.segmentation.sam_segmenter import (
    DEFAULT_MODEL_DIR,
    SamSegmenter,
)

__all__ = ["DEFAULT_MODEL_DIR", "Segmenter", "SegmenterWorker"]


class SegmenterWorker(QObject):
    """Worker object that drives :class:`SamSegmenter` in a background thread.

    Signals:
        model_loaded(str): Emitted with the model name when loaded successfully.
        model_error(str): Emitted on model load failure with error message.
        mask_ready(ndarray): Emitted with the binary mask (HxW, uint8).
        processing_started: Emitted before inference begins.
        processing_finished: Emitted after inference completes.
    """

    model_loaded = Signal(str)
    model_error = Signal(str)
    mask_ready = Signal(object)  # numpy array
    processing_started = Signal()
    processing_finished = Signal()

    def __init__(
        self,
        model_dir=DEFAULT_MODEL_DIR,
        engine: SegmentationEngine | None = None,
    ):
        super().__init__()
        # Default to the SAM 2 core; tests inject a fake engine here.
        self._core: SegmentationEngine = (
            engine if engine is not None else SamSegmenter(model_dir)
        )

    @property
    def registry(self):
        """The core's :class:`ModelRegistry` (used by the public facade)."""
        return self._core.registry

    @Slot(object)
    def load_model(self, model_name: str | None = None):
        """Load the SAM 2 model in the background thread.

        Resolves ``None`` to the persisted active model and emits the name the
        core actually loaded. Persisting the active model is the catalog's job
        on the GUI thread (see :class:`Segmenter`); the worker never writes
        QSettings, so there is no cross-thread write/read race.
        """
        try:
            if model_name is None:
                model_name = app_settings.get_active_model() or None

            loaded = self._core.load_model(model_name)
            self.model_loaded.emit(loaded)

        except Exception as e:
            self.model_error.emit(str(e))

    @Slot(object, object)
    def segment(self, image: np.ndarray, points: list[dict]):
        """Run SAM 2 segmentation with point prompts.

        Args:
            image: RGB/RGBA numpy array.
            points: List of dicts with keys: x, y, label (1=positive, 0=negative).
        """
        if len(points) == 0:
            return

        if not self._core.is_loaded:
            self.model_error.emit("Model not loaded yet")
            return

        self.processing_started.emit()
        try:
            mask = self._core.segment(image, points)
            if mask is not None:
                self.mask_ready.emit(mask)
        except Exception as e:
            self.model_error.emit(
                f"Segmentation failed: {e}\n{traceback.format_exc()}"
            )
        finally:
            self.processing_finished.emit()


class Segmenter(QObject):
    """Public interface for the SAM 2 segmentation service.

    Manages the worker thread and exposes signals to the rest of the application.
    Supports dynamic model switching at runtime.
    """

    model_loaded = Signal(str)
    model_error = Signal(str)
    mask_ready = Signal(object)
    processing_started = Signal()
    processing_finished = Signal()

    # Internal dispatch signals that route calls into the background thread
    _load_requested = Signal(object)    # model_name (str | None)
    _segment_requested = Signal(object, object)  # image, points

    def __init__(self, parent=None, engine: SegmentationEngine | None = None):
        super().__init__(parent)
        self._worker = SegmenterWorker(engine=engine)
        self._runner = WorkerThread(self._worker)

        # Single source of truth for model identity + active-model state. The
        # segmenter owns the inference thread; the catalog owns the metadata.
        self._catalog = ModelCatalog(self._worker.registry, parent=self)

        # When a load finishes, the catalog (GUI thread, sole writer of the
        # active model) records whatever name the core actually loaded. This
        # runs before the public ``model_loaded`` is re-emitted, so any listener
        # that re-renders from the catalog sees a consistent active-model name.
        # Persist-only: the catalog's setter does NOT trigger a load, so this
        # cannot kick off a second load of the model that just finished.
        self._worker.model_loaded.connect(self._on_worker_model_loaded)

        # Forward worker signals to our own
        self._worker.model_loaded.connect(self.model_loaded)
        self._worker.model_error.connect(self.model_error)
        self._worker.mask_ready.connect(self.mask_ready)
        self._worker.processing_started.connect(self.processing_started)
        self._worker.processing_finished.connect(self.processing_finished)

        # Route load/segment calls into the worker thread via queued connections
        self._load_requested.connect(self._worker.load_model)
        self._segment_requested.connect(self._worker.segment)

        # Persistent thread: work is dispatched via the queued signals above.
        self._runner.start()

    # ── Model management ───────────────────────────────────────────────────

    @Slot(str)
    def _on_worker_model_loaded(self, loaded: str) -> None:
        """Record the loaded model as active in the catalog (GUI thread).

        The worker only emits the name it loaded; the catalog is the sole
        writer of the persisted active model. Its setter is noop-guarded and
        persist-only, so a user-initiated ``set_active_model`` (which already
        recorded the name) skips re-emitting, and a ``None → default`` resolve
        records the resolved name and fires ``active_model_changed`` exactly
        once. Crucially the catalog setter never starts a load, so there is no
        reload loop with the load that just completed.
        """
        self._catalog.set_active_model(loaded)

    @property
    def catalog(self) -> ModelCatalog:
        """The model catalog: model identity + active-model state + signals."""
        return self._catalog

    @property
    def active_model_name(self) -> str | None:
        """The currently active model name, or ``None`` if none set.

        A read-only convenience that delegates to the catalog. Choosing the
        active model goes through :meth:`set_active_model`.
        """
        return self._catalog.active_model_name

    def load_model(self, model_name: str | None = None):
        """Queue model loading in the background thread."""
        self._load_requested.emit(model_name)

    def set_active_model(self, model_name: str) -> None:
        """Record *model_name* as active (via the catalog) and reload it.

        The one place that couples the catalog's active-model selection to an
        off-thread checkpoint reload — there is no longer a separate
        property-setter that silently skips the load.
        """
        self._catalog.set_active_model(model_name)
        self.load_model(model_name)

    def segment(self, image: np.ndarray, points: list[dict]):
        """Queue a segmentation task in the background thread."""
        self._segment_requested.emit(image, points)

    def shutdown(self):
        """Stop the background thread and clean up."""
        self._runner.stop()
