"""Model Manager dialog — overview, download, delete, and select active SAM 2 models.

Presents the SAM 2 variants as a list of cards (KDE HIG style: themed icons,
plain-language descriptions, accent for the active item, never color alone).
Each card downloads in its own ``QThread`` with inline progress, can be deleted
(red trash), and the active model is chosen with a visible "Use" action.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from typing import Protocol

from sticker_creator.segmentation.model_catalog import ModelCatalog, ModelInfo
from sticker_creator.segmentation.model_installer import ModelInstaller


class ModelActivator(Protocol):
    """The one capability the dialog needs to switch the active model.

    A seam far narrower than the whole :class:`Segmenter`, which satisfies it.
    Crucially this is NOT ``ModelCatalog.set_active_model``: the catalog only
    *persists* the selection and emits ``active_model_changed``, whereas
    ``Segmenter.set_active_model`` ALSO queues an off-thread checkpoint
    (re)load. Driving activation through the catalog alone would persist the
    choice but never load the new model — a regression. So the dialog reads
    state from the catalog and routes the "Use" action through this activator.
    """

    def set_active_model(self, name: str) -> None: ...


def _themed(*names: str) -> QIcon:
    """Return the first available themed icon from ``names``."""
    for n in names:
        icon = QIcon.fromTheme(n)
        if not icon.isNull():
            return icon
    return QIcon()


class ModelManager(QDialog):
    """Dialog for managing SAM 2 model checkpoints.

    A dumb view over :class:`ModelInstaller`: it builds cards from the catalog,
    relays button clicks into the installer, and re-renders from the installer's
    signals (``progress`` updates a row's bar; ``finished`` / ``failed`` /
    ``capacity_reached`` refresh and/or show the inline error bar). All download
    orchestration — the in-flight set, the concurrency cap, the catalog
    book-keeping — lives in the installer, not here. The catalog's own
    ``models_changed`` / ``active_model_changed`` signals re-render the rest of
    the app, so this dialog exposes no change signal of its own.
    """

    def __init__(
        self,
        catalog: ModelCatalog,
        activator: ModelActivator,
        parent: QWidget | None = None,
        installer: ModelInstaller | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Manage Models")
        self.setMinimumWidth(640)
        self.setMinimumHeight(480)

        # Read-only model state comes from the catalog; activation (which also
        # triggers an off-thread reload) goes through the narrow activator seam.
        self._catalog = catalog
        self._activator = activator
        # The dialog owns its installer by default; tests/wiring may inject one.
        self._installer = installer or ModelInstaller(self._catalog, self)
        self._installer.progress.connect(self._on_download_progress)
        self._installer.finished.connect(self._on_download_finished)
        self._installer.failed.connect(self._on_download_error)
        self._installer.capacity_reached.connect(self._on_capacity_reached)

        self._build_ui()
        self.refresh()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(16, 16, 16, 16)

        # Header — themed icon + heading + explanation.
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        icon_lbl = QLabel()
        head_icon = _themed("applications-science", "preferences-system", "download")
        if not head_icon.isNull():
            icon_lbl.setPixmap(head_icon.pixmap(32, 32))
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignTop)
        header_row.addWidget(icon_lbl)

        head_text = QVBoxLayout()
        head_text.setSpacing(2)
        title = QLabel("Segmentation models")
        title.setObjectName("DialogHeading")
        head_text.addWidget(title)
        subtitle = QLabel(
            "Choose which SAM 2 model extracts stickers. Larger models trace "
            "edges more precisely but are slower to run."
        )
        subtitle.setObjectName("DialogSubtitle")
        subtitle.setWordWrap(True)
        head_text.addWidget(subtitle)
        header_row.addLayout(head_text, stretch=1)
        layout.addLayout(header_row)

        # Dismissible inline error bar (hidden until a download fails).
        self._error_bar = QFrame()
        self._error_bar.setObjectName("InlineAlert")
        self._error_bar.setProperty("severity", "error")
        err_layout = QHBoxLayout(self._error_bar)
        err_layout.setContentsMargins(10, 8, 8, 8)
        err_layout.setSpacing(8)
        err_icon = QLabel()
        ei = _themed("dialog-error", "data-error")
        if not ei.isNull():
            err_icon.setPixmap(ei.pixmap(16, 16))
        err_layout.addWidget(err_icon)
        self._error_label = QLabel()
        self._error_label.setWordWrap(True)
        err_layout.addWidget(self._error_label, stretch=1)
        err_dismiss = QPushButton("Dismiss")
        err_dismiss.setFlat(True)
        err_dismiss.clicked.connect(self._hide_error)
        err_layout.addWidget(err_dismiss)
        self._error_bar.setVisible(False)
        layout.addWidget(self._error_bar)

        # Scrollable model cards.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._rows_container = QWidget()
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setSpacing(8)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.addStretch()
        scroll.setWidget(self._rows_container)
        layout.addWidget(scroll, stretch=1)

        # Standard dialog button box.
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    # ── Public API ─────────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Rebuild the model cards from the catalog's current state."""
        self._clear_rows()
        for model_info in self._catalog.models():
            self._add_card(model_info)
        self._rows_layout.addStretch()

    # ── Card management ────────────────────────────────────────────────────

    def _clear_rows(self) -> None:
        """Remove all dynamically created card widgets and the trailing stretch."""
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget() if item else None
            if widget is not None:
                # Reparent out immediately so the old card stops painting now;
                # deleteLater alone leaves it visible (and overlapping the new
                # cards) until the event loop runs.
                widget.setParent(None)
                widget.deleteLater()

    def _add_card(self, model_info: ModelInfo) -> None:
        """Add one model card to the layout."""
        name = model_info.name
        size = model_info.size
        is_downloaded = model_info.is_downloaded
        is_active = model_info.is_active
        is_downloading = self._installer.is_downloading(name)
        title, desc = model_info.label, model_info.description

        state = (
            "downloading" if is_downloading
            else "active" if is_active
            else "ready" if is_downloaded
            else "available"
        )

        card = QFrame()
        card.setObjectName("ModelCard")
        card.setProperty("state", state)
        card.setProperty("model_name", name)
        cl = QHBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(14)

        # Leading package icon — grayed when not yet on disk, solid once
        # downloaded. The active model is conveyed separately (pill + border).
        icon_lbl = QLabel()
        icon_lbl.setFixedSize(32, 32)
        pkg = _themed("package-x-generic", "application-x-archive", "package")
        if not pkg.isNull():
            mode = QIcon.Mode.Normal if is_downloaded else QIcon.Mode.Disabled
            icon_lbl.setPixmap(pkg.pixmap(32, 32, mode))
        icon_lbl.setToolTip("Downloaded" if is_downloaded else "Not downloaded")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.addWidget(icon_lbl)

        # Text block: title (+ Active pill), description, meta, progress.
        text = QVBoxLayout()
        text.setSpacing(3)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("CardTitle")
        text.addWidget(title_lbl)

        if desc:
            desc_lbl = QLabel(desc)
            desc_lbl.setObjectName("CardSubtitle")
            desc_lbl.setWordWrap(True)
            text.addWidget(desc_lbl)

        # Explicit status word + size, in plain language. The active model is
        # shown by the highlighted card border; "In use" here is the matching
        # text cue so the state isn't conveyed by color alone.
        status_word = (
            "Downloading…" if is_downloading
            else "In use" if is_active
            else "Installed" if is_downloaded
            else "Not installed"
        )
        meta_lbl = QLabel(f"{status_word}  ·  {size}")
        meta_lbl.setObjectName("CardMeta")
        text.addWidget(meta_lbl)

        progress_bar = QProgressBar()
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setFormat("Downloading… %p%")
        progress_bar.setVisible(is_downloading)
        text.addWidget(progress_bar)

        cl.addLayout(text, stretch=1)

        # Action area.
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        if is_downloading:
            cancel_btn = QPushButton("Cancel")
            cancel_btn.setIcon(_themed("process-stop", "dialog-cancel"))
            cancel_btn.clicked.connect(lambda _=False, n=name: self._on_cancel_download(n))
            actions.addWidget(cancel_btn)
        elif is_downloaded and not is_active:
            use_btn = QPushButton("Use")
            use_btn.setObjectName("PrimaryButton")
            use_btn.setIcon(_themed("dialog-ok-apply", "checkmark", "dialog-ok"))
            use_btn.clicked.connect(lambda _=False, n=name: self._activate(n))
            actions.addWidget(use_btn)
            delete_btn = QPushButton("Delete")
            delete_btn.setIcon(_themed("edit-delete"))
            delete_btn.clicked.connect(lambda _=False, n=name: self._on_delete(n))
            actions.addWidget(delete_btn)
        elif is_downloaded and is_active:
            # The in-use model can't be deleted; the pill conveys its state and
            # no action is offered. Switch to another model first to remove it.
            pass
        else:
            download_btn = QPushButton("Download")
            download_btn.setObjectName("PrimaryButton")
            download_btn.setIcon(_themed("download", "folder-download"))
            download_btn.clicked.connect(lambda _=False, n=name: self._on_download(n))
            actions.addWidget(download_btn)

        cl.addLayout(actions)

        # Store references for inline progress updates.
        card.setProperty("progress_bar", progress_bar)

        self._rows_layout.addWidget(card)

    # ── Inline error bar ─────────────────────────────────────────────────────

    def _show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_bar.setVisible(True)

    def _hide_error(self) -> None:
        self._error_bar.setVisible(False)

    # ── Slot handlers ─────────────────────────────────────────────────────

    def _activate(self, name: str) -> None:
        """Make ``name`` the active model."""
        if name == self._catalog.active_model_name:
            return
        self._activator.set_active_model(name)
        self.refresh()

    @Slot(str)
    def _on_download(self, model_name: str) -> None:
        """Relay a download request to the installer and re-render on success."""
        # The installer enforces the cap and emits capacity_reached when full;
        # we only refresh the cards when the download actually started.
        self._hide_error()
        if self._installer.start_download(model_name):
            self.refresh()

    @Slot(str)
    def _on_cancel_download(self, model_name: str) -> None:
        """Cancel an ongoing download via the installer."""
        self._installer.cancel_download(model_name)
        self.refresh()

    @Slot(str)
    def _on_delete(self, model_name: str) -> None:
        """Delete a downloaded checkpoint file via the installer."""
        self._installer.delete_model(model_name)
        self.refresh()

    @Slot(int)
    def _on_capacity_reached(self, max_downloads: int) -> None:
        """Render the cap message when the installer refuses a new download."""
        self._show_error(
            f"A maximum of {max_downloads} downloads can run at "
            "once. Wait for one to finish before starting another."
        )

    @Slot(str, int)
    def _on_download_progress(self, model_name: str, pct: int) -> None:
        """Update the progress bar for a downloading model without a full rebuild."""
        if pct >= 100:
            return
        for i in range(self._rows_layout.count()):
            item = self._rows_layout.itemAt(i)
            widget = item.widget() if item else None
            if widget is not None and widget.property("model_name") == model_name:
                pb: QProgressBar | None = widget.property("progress_bar")
                if pb:
                    pb.setValue(pct)
                break

    @Slot(str, object)
    def _on_download_finished(self, model_name: str, path: object) -> None:
        """Re-render once the installer reports a completed download."""
        self.refresh()

    @Slot(str, str)
    def _on_download_error(self, model_name: str, error_msg: str) -> None:
        """Show the inline error bar when the installer reports a failure."""
        title = self._catalog.label_for(model_name)
        self._show_error(f"Could not download {title}: {error_msg}")
        self.refresh()
