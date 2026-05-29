"""SAM 2 model checkpoint downloader with background-thread progress signals.

Provides a QObject-based worker that downloads model checkpoints from Meta's
official SAM 2 release server and emits progress/finished/error signals so the
UI can stay responsive during the download.

The checkpoint directory is *injected*: the worker resolves every path through
a :class:`ModelRegistry` built over the directory passed to its constructor, so
:class:`ModelRegistry` remains the single directory authority. ``MODEL_DIR`` is
only the production *default* (the user-writable data dir); tests and callers
that want a different directory pass ``model_dir=`` instead.
"""

from pathlib import Path

import requests
from PySide6.QtCore import QObject, Signal, Slot

from sticker_creator.utils.paths import user_model_dir
from sticker_creator.segmentation.model_registry import (
    MODEL_SIZES,
    MODEL_URLS,
    ModelRegistry,
)

# Default directory where checkpoints are stored (user-writable; XDG_DATA_HOME).
# Used only when no directory is injected into ``ModelDownloader``.
MODEL_DIR = user_model_dir()

# Catalogue facts (URLs, sizes, valid-size threshold) live in the registry —
# re-exported here for callers that already import them from this module.
__all__ = ["MODEL_DIR", "MODEL_SIZES", "MODEL_URLS", "ModelDownloader"]

# Default headers to avoid 403 responses from Meta's CDN
_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}


class ModelDownloader(QObject):
    """Downloads a SAM 2 checkpoint in a background thread.

    Signals:
        progress: Emitted with an integer percentage (0–100).
        finished: Emitted with the Path to the downloaded checkpoint file.
        error:    Emitted with an error message string.
    """

    progress = Signal(int)
    finished = Signal(object)  # Path
    error = Signal(str)

    def __init__(
        self,
        model_name: str = "sam2.1_hiera_tiny",
        parent: QObject | None = None,
        model_dir: str | Path = MODEL_DIR,
    ):
        super().__init__(parent)
        self.model_name = model_name
        self._abort = False
        # The registry is the directory authority; build it once over the
        # injected dir so every path below routes through it.
        self._registry = ModelRegistry(model_dir)

    def abort(self) -> None:
        """Signal the download to stop at the next chunk."""
        self._abort = True

    @Slot()
    def run(self) -> None:
        """Execute the download. Call this from a QThread."""
        self._abort = False

        if self.model_name not in MODEL_URLS:
            self.error.emit(
                f"Unknown model '{self.model_name}'. "
                f"Available: {', '.join(MODEL_URLS.keys())}"
            )
            return

        url = MODEL_URLS[self.model_name]
        # Resolve every path through the injected registry — the single
        # directory authority.
        output_path = self._registry.checkpoint_path(self.model_name)

        # Already exists with a plausible size — skip download
        if self._registry.is_downloaded(self.model_name):
            self.progress.emit(100)
            self.finished.emit(output_path)
            return

        # Remove a corrupted/incomplete file if present
        if output_path.exists():
            output_path.unlink()

        self._registry.model_dir.mkdir(parents=True, exist_ok=True)

        try:
            response = requests.get(
                url, stream=True, timeout=30, headers=_DEFAULT_HEADERS
            )
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0

            with open(output_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if self._abort:
                        f.close()
                        output_path.unlink(missing_ok=True)
                        return

                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            pct = int(downloaded / total_size * 100)
                            self.progress.emit(pct)

            self.progress.emit(100)
            self.finished.emit(output_path)

        except requests.RequestException as e:
            output_path.unlink(missing_ok=True)
            self.error.emit(f"Download failed: {e}")
        except OSError as e:
            output_path.unlink(missing_ok=True)
            self.error.emit(f"File error: {e}")
