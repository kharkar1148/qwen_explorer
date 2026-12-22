"""Project paths shared by the model loader, downloader, and CLIs."""

from pathlib import Path


# Model files live in the repository's lowercase qwen/ folder, one subfolder per mode.
MODEL_ROOT = Path(__file__).resolve().parent.parent / "qwen"


def model_dir_for(mode):
    """Return the default model folder for a profile such as base or instruct."""
    return MODEL_ROOT / mode
