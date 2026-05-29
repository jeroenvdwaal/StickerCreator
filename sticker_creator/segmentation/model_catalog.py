"""The Model Catalog — single source of truth for SAM 2 model identity + state.

Everything the UI needs to *talk about* a segmentation model lives here: the
known variants, their friendly labels and plain-language descriptions, their
on-disk download status, and which one is active. It folds together what used
to be smeared across four modules — the ad-hoc ``available_models()`` dict in
``segmenter.py``, the ``_MODEL_META`` table in ``model_manager.py``, the
``KNOWN_MODELS``/``MODEL_SIZES`` constants, and the active-model
property-setter-vs-method duplication.

The catalog is the public face widgets and ``MainWindow`` query; it delegates
the pathlib/config-map facts to :class:`ModelRegistry` (which keeps earning its
keep as the filesystem-validity authority) and persists the active-model name
through :mod:`sticker_creator.utils.settings`.

It is a ``QObject`` so it can announce changes via :data:`models_changed` /
:data:`active_model_changed`, but it touches no widgets and owns no thread —
mirroring :class:`StickerSession`, the whole thing is drivable headless. Loading
a model still happens off-thread in the :class:`Segmenter`; the catalog only
records *which* model is active and lets listeners re-render from one source.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from sticker_creator.utils import settings as app_settings
from sticker_creator.segmentation.model_registry import (
    KNOWN_MODELS,
    MODEL_SIZES,
    ModelRegistry,
)

__all__ = ["ModelInfo", "ModelCatalog"]


# Friendly name + one-line, jargon-free description per checkpoint. This is the
# canonical home for model presentation metadata (it used to live as
# ``_MODEL_META`` in the model-manager widget).
_MODEL_META: dict[str, tuple[str, str]] = {
    "sam2.1_hiera_tiny": (
        "Tiny",
        "Fastest. A great default — works well on any hardware.",
    ),
    "sam2.1_hiera_small": (
        "Small",
        "A little slower than Tiny, with slightly cleaner edges.",
    ),
    "sam2.1_hiera_base_plus": (
        "Base+",
        "Balanced speed and edge accuracy.",
    ),
    "sam2.1_hiera_large": (
        "Large",
        "Best edge accuracy. Needs more memory and time.",
    ),
}


@dataclass(frozen=True)
class ModelInfo:
    """Everything the UI needs to render one model row.

    A single rich record replacing the ad-hoc dicts that ``available_models()``
    and ``_MODEL_META`` used to hand around separately.
    """

    name: str               # checkpoint stem, e.g. "sam2.1_hiera_tiny"
    label: str              # friendly name, e.g. "Tiny"
    description: str        # one-line, jargon-free blurb
    size: str               # human-readable size, e.g. "~148 MB"
    path: Path | None       # checkpoint path when downloaded, else None
    is_downloaded: bool
    is_active: bool


class ModelCatalog(QObject):
    """Single source of truth for model identity + active-model state.

    Signals:
        models_changed: Emitted when the set of available models changes
            (a checkpoint was downloaded or deleted) so views re-render.
        active_model_changed(object): Emitted with the active model name
            (``str`` or ``None``) whenever the active selection changes.
    """

    models_changed = Signal()
    active_model_changed = Signal(object)  # str | None

    def __init__(
        self,
        registry: ModelRegistry,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._registry = registry

    # ── Registry access ──────────────────────────────────────────────────────

    @property
    def registry(self) -> ModelRegistry:
        """The filesystem-backed checkpoint catalogue this catalog wraps."""
        return self._registry

    # ── Active model ─────────────────────────────────────────────────────────

    @property
    def active_model_name(self) -> str | None:
        """The persisted active model name, or ``None`` if none set."""
        return app_settings.get_active_model()

    def set_active_model(self, model_name: str) -> None:
        """Persist *model_name* as active and announce the change.

        The one unambiguous way to choose the active model — it replaces both
        the old ``active_model_name`` property setter and the duplicate
        ``Segmenter.set_active_model`` book-keeping. Loading the checkpoint is a
        separate, off-thread concern the :class:`Segmenter` drives.
        """
        if model_name == self.active_model_name:
            return
        app_settings.set_active_model(model_name)
        self.active_model_changed.emit(model_name)

    def clear_active_model(self) -> None:
        """Forget the active model (e.g. after its checkpoint is deleted)."""
        if self.active_model_name is None:
            return
        app_settings.clear_active_model()
        self.active_model_changed.emit(None)

    # ── Queries ──────────────────────────────────────────────────────────────

    def models(self) -> list[ModelInfo]:
        """Rich info for every known variant, smallest first.

        The single authoritative model listing — it replaces the ad-hoc
        list-of-dicts in the old ``Segmenter.available_models()`` and the
        widget-local ``_MODEL_META`` lookups.
        """
        active = self.active_model_name
        result: list[ModelInfo] = []
        for name in KNOWN_MODELS:
            label, description = _MODEL_META.get(name, (name, ""))
            is_downloaded = self._registry.is_downloaded(name)
            result.append(
                ModelInfo(
                    name=name,
                    label=label,
                    description=description,
                    size=MODEL_SIZES.get(name, "unknown"),
                    path=self._registry.checkpoint_path(name) if is_downloaded else None,
                    is_downloaded=is_downloaded,
                    is_active=name == active,
                )
            )
        return result

    def label_for(self, model_name: str) -> str:
        """Friendly label for a model name (falls back to the name itself)."""
        return _MODEL_META.get(model_name, (model_name, ""))[0]

    # ── Mutations announced as change signals ────────────────────────────────

    def notify_downloaded(self) -> None:
        """Announce that the set of downloaded checkpoints changed.

        Called after a download completes so views re-query :meth:`models`.
        """
        self.models_changed.emit()

    def delete_model(self, model_name: str) -> bool:
        """Delete a downloaded checkpoint. Returns ``True`` on success.

        Clears the active selection if it pointed at the deleted model, then
        announces both the active-model and downloaded-set changes.
        """
        ckpt = self._registry.checkpoint_path(model_name)
        if not ckpt.exists():
            return False
        ckpt.unlink()
        if self.active_model_name == model_name:
            self.clear_active_model()
        self.models_changed.emit()
        return True
