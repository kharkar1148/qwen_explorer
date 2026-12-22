"""Project paths shared by the model loader, downloader, and CLIs."""

from pathlib import Path


# The model lives next to the package, in the repository's lowercase qwen/ folder.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "qwen"
