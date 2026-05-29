"""The Model Installer — headless orchestration of checkpoint downloads.

Owns the *install-set* side of model management: the in-flight downloads, the
concurrency cap, and the catalog book-keeping that follows a finished download
or a deletion. This is the seam that used to be trapped inside the
:class:`~sticker_creator.widgets.model_manager.ModelManager` dialog as the
``_downloads`` dict, the ``_active_download_count`` counter, the
``_MAX_CONCURRENT_DOWNLOADS`` cap, the ``_DownloadHandle`` inner class, and the
``_on_download`` / ``_on_cancel_download`` / ``_on_download_*`` slots — all of
which made the orchestration only reachable through a ``QDialog``.

Mirroring :class:`~sticker_creator.workflow.StickerWorkflow` and
:class:`~sticker_creator.session.StickerSession`, this is a small ``QObject``
that touches no widgets and imports no ``QDialog``. It announces what happened
via signals (:data:`progress`, :data:`finished`, :data:`failed`,
:data:`capacity_reached`) and leaves the dialog to *render* — the dialog turns
``capacity_reached`` into its inline error text, ``progress`` into a row's
progress bar, and ``finished`` / ``failed`` into a refresh. The catalog's own
``models_changed`` / ``active_model_changed`` signals re-render the rest of the
app, exactly as before.

The download worker is made injectable so the loop can be driven headless in a
test with no network and no real ``QThread``:

* ``downloader_factory`` builds the per-download worker (a ``ModelDownloader``
  by default). A test passes a fake that emits ``progress`` / ``finished`` /
  ``error`` on demand.
* ``runner_factory`` builds the thing that runs the worker's ``run()`` off the
  GUI thread (a :class:`~sticker_creator.utils.worker_thread.WorkerThread` by
  default). A test passes a synchronous runner that calls ``run()`` inline, so
  the whole start → progress → finished path completes without an event loop.

A test then constructs ``ModelInstaller(catalog, downloader_factory=...,
runner_factory=...)`` and drives ``start_download`` / ``cancel_download`` /
``delete_model`` end-to-end with no dialog.
"""

from __future__ import annotations

from typing import Callable, Protocol

from PySide6.QtCore import QObject, Signal, Slot

from sticker_creator.segmentation.model_catalog import ModelCatalog
from sticker_creator.utils.model_downloader import ModelDownloader
from sticker_creator.utils.worker_thread import WorkerThread


# Maximum simultaneous downloads allowed.
MAX_CONCURRENT_DOWNLOADS = 3


class _Runner(Protocol):
    """The minimal slice of :class:`WorkerThread` the installer relies on."""

    def start(self, on_started: Callable[[], None] | None = None) -> None: ...

    def stop(self, timeout_ms: int = ...) -> None: ...


# Factory aliases: injectable so a headless test can swap in fakes. The
# downloader is any ``QObject`` exposing ``run()`` / ``abort()`` and the
# ``progress(int)`` / ``finished(object)`` / ``error(str)`` signals; the runner
# is anything with ``start(on_started)`` / ``stop()`` (a ``WorkerThread`` here).
DownloaderFactory = Callable[[str], QObject]
RunnerFactory = Callable[[QObject], _Runner]


class _DownloadHandle(QObject):
    """Tracks one in-flight download.

    Owns the downloader worker and its runner, and forwards the worker's
    per-download signals up to the installer tagged with the model name so the
    installer (and through it, the dialog) can route them to the right row.
    """

    progress = Signal(str, int)       # model_name, percentage
    finished = Signal(str, object)    # model_name, Path
    error = Signal(str, str)          # model_name, error_message

    def __init__(
        self,
        model_name: str,
        downloader_factory: DownloaderFactory,
        runner_factory: RunnerFactory,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.model_name = model_name
        self._downloader = downloader_factory(model_name)
        self._runner = runner_factory(self._downloader)

        # Forward signals.
        self._downloader.progress.connect(self._on_progress)
        self._downloader.finished.connect(self._on_finished)
        self._downloader.error.connect(self._on_error)

    def start(self) -> None:
        """Begin the download in the background runner."""
        self._runner.start(on_started=self._downloader.run)

    def abort(self) -> None:
        """Cancel the download and tear the runner down."""
        self._downloader.abort()
        self._runner.stop()

    @Slot(int)
    def _on_progress(self, pct: int) -> None:
        self.progress.emit(self.model_name, pct)

    @Slot(object)
    def _on_finished(self, path: object) -> None:
        self.finished.emit(self.model_name, path)
        self._runner.stop()

    @Slot(str)
    def _on_error(self, msg: str) -> None:
        self.error.emit(self.model_name, msg)
        self._runner.stop()


class ModelInstaller(QObject):
    """Orchestrates SAM 2 checkpoint downloads + deletions over a catalog.

    Owns the in-flight download set, the concurrency counter, and the cap; calls
    :meth:`ModelCatalog.notify_downloaded` on a finished download and delegates
    deletion to :meth:`ModelCatalog.delete_model`. Touches no widgets.

    Signals:
        progress(str, int): a download advanced; ``(model_name, percentage)``.
        finished(str, object): a download completed; ``(model_name, Path)``.
            The catalog's ``models_changed`` has already fired by then.
        failed(str, str): a download failed; ``(model_name, error_message)``.
        capacity_reached(int): a ``start_download`` was refused because the
            concurrency cap (the argument) was already hit. The view renders the
            user-facing message; the installer only signals the fact.
    """

    progress = Signal(str, int)
    finished = Signal(str, object)
    failed = Signal(str, str)
    capacity_reached = Signal(int)

    MAX_CONCURRENT_DOWNLOADS = MAX_CONCURRENT_DOWNLOADS

    def __init__(
        self,
        catalog: ModelCatalog,
        parent: QObject | None = None,
        downloader_factory: DownloaderFactory | None = None,
        runner_factory: RunnerFactory = WorkerThread,
    ) -> None:
        super().__init__(parent)
        self._catalog = catalog
        # Injectable so a headless test can swap the network worker / real
        # thread for fakes; default to the real download stack for app use.
        # The default factory binds the catalog's registry directory so the
        # whole install path shares one directory authority (the registry)
        # rather than the downloader falling back to its own MODEL_DIR default.
        if downloader_factory is None:
            model_dir = catalog.registry.model_dir
            downloader_factory = lambda name: ModelDownloader(name, model_dir=model_dir)
        self._downloader_factory = downloader_factory
        self._runner_factory = runner_factory
        self._downloads: dict[str, _DownloadHandle] = {}
        self._active_download_count = 0

    # ── Queries ──────────────────────────────────────────────────────────────

    def is_downloading(self, model_name: str) -> bool:
        """Whether a download for *model_name* is currently in flight."""
        return model_name in self._downloads

    @property
    def active_download_count(self) -> int:
        """How many downloads are currently in flight."""
        return self._active_download_count

    @property
    def is_at_capacity(self) -> bool:
        """Whether the concurrency cap is reached (no new download allowed)."""
        return self._active_download_count >= MAX_CONCURRENT_DOWNLOADS

    # ── Download orchestration ─────────────────────────────────────────────────

    @Slot(str)
    def start_download(self, model_name: str) -> bool:
        """Begin downloading *model_name* in the background.

        No-op (returns ``False``) when that model is already downloading. When
        the concurrency cap is already reached, refuses the request, emits
        :data:`capacity_reached`, and returns ``False``. Otherwise records the
        download, starts it, and returns ``True``.
        """
        if model_name in self._downloads:
            return False  # already downloading

        if self.is_at_capacity:
            self.capacity_reached.emit(MAX_CONCURRENT_DOWNLOADS)
            return False

        handle = _DownloadHandle(
            model_name,
            self._downloader_factory,
            self._runner_factory,
            self,
        )
        handle.progress.connect(self._on_download_progress)
        handle.finished.connect(self._on_download_finished)
        handle.error.connect(self._on_download_error)

        self._downloads[model_name] = handle
        self._active_download_count += 1
        handle.start()
        return True

    @Slot(str)
    def cancel_download(self, model_name: str) -> None:
        """Cancel an in-flight download and drop it from the set."""
        handle = self._downloads.pop(model_name, None)
        if handle is not None:
            handle.abort()
            self._active_download_count -= 1

    # ── Deletion (thin pass-through to the catalog) ────────────────────────────

    def delete_model(self, model_name: str) -> bool:
        """Delete a downloaded checkpoint. Returns ``True`` on success.

        Pure install-set state, so it lives here — but it carries no
        orchestration of its own, so it is a thin pass-through to
        :meth:`ModelCatalog.delete_model` (which clears the active selection if
        it pointed at the deleted model and announces the change). The
        "can't delete the active model" rule is a view affordance and stays in
        the dialog.
        """
        return self._catalog.delete_model(model_name)

    # ── Worker signal handlers ─────────────────────────────────────────────────

    @Slot(str, int)
    def _on_download_progress(self, model_name: str, pct: int) -> None:
        self.progress.emit(model_name, pct)

    @Slot(str, object)
    def _on_download_finished(self, model_name: str, path: object) -> None:
        self._downloads.pop(model_name, None)
        self._active_download_count -= 1
        self._catalog.notify_downloaded()
        self.finished.emit(model_name, path)

    @Slot(str, str)
    def _on_download_error(self, model_name: str, error_msg: str) -> None:
        self._downloads.pop(model_name, None)
        self._active_download_count -= 1
        self.failed.emit(model_name, error_msg)
