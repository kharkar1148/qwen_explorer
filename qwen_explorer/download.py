#!/usr/bin/env python3
"""Download and verify the pinned Qwen2.5-0.5B files needed by Model Explorer.

The model is hosted on Hugging Face and is about 950 MB on disk. Run:
    poetry run qwen-download-model

To verify an existing local copy without downloading anything:
    poetry run qwen-download-model --check-only
"""

import argparse
import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from .paths import DEFAULT_MODEL_DIR


# Pinned to one Hugging Face commit so everyone gets the same tested model.
MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"

# Only these three files are needed to run inference and the Logit Lens.
# The expected SHA-256 checksums catch incomplete or corrupted downloads.
MODEL_FILES = {
    "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
}


def sha256_of(path):
    """Return the SHA-256 checksum of a file without loading it all into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_existing_files(model_dir):
    """Raise a clear error if any required model file is missing or altered."""
    problems = []
    for filename, expected_hash in MODEL_FILES.items():
        path = model_dir / filename
        if not path.is_file():
            problems.append(f"missing: {filename}")
        elif sha256_of(path) != expected_hash:
            problems.append(f"checksum mismatch: {filename}")

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise RuntimeError(
            f"Model check failed in {model_dir}:\n{details}\n"
            "Run without --check-only to download missing files; "
            "use --force to replace files with mismatched checksums."
        )

    print(f"All model files in {model_dir} match the pinned SHA-256 checksums.")


def download_or_verify(filename, expected_hash, model_dir, force):
    """Download one pinned model file, or reuse an already verified copy."""
    destination = model_dir / filename
    if destination.is_file() and sha256_of(destination) == expected_hash:
        print(f"Already verified: {filename}")
        return

    if destination.exists() and not force:
        raise RuntimeError(
            f"{destination} exists but does not match the expected checksum. "
            "Run again with --force to download a clean copy."
        )

    print(f"Downloading {filename} ...", flush=True)
    downloaded_path = Path(
        hf_hub_download(
            repo_id=MODEL_ID,
            filename=filename,
            revision=MODEL_REVISION,
            local_dir=str(model_dir),
            force_download=force,
        )
    )
    actual_hash = sha256_of(downloaded_path)
    if actual_hash != expected_hash:
        raise RuntimeError(f"Checksum mismatch after downloading {filename}.")

    print(f"Verified: {filename}")
    return downloaded_path


def main():
    """Parse options, then verify or download all required model files."""
    parser = argparse.ArgumentParser(
        description="Download and verify the pinned Qwen2.5-0.5B model files."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Destination folder for the model files (default: ./qwen).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files whose checksums do not match.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without using the network.",
    )
    args = parser.parse_args()
    if args.force and args.check_only:
        parser.error("--force and --check-only cannot be used together.")

    model_dir = args.model_dir.expanduser().resolve()
    try:
        if args.check_only:
            check_existing_files(model_dir)
            return 0

        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"Source: https://huggingface.co/{MODEL_ID} (revision {MODEL_REVISION})")
        for filename, expected_hash in MODEL_FILES.items():
            download_or_verify(filename, expected_hash, model_dir, args.force)
        check_existing_files(model_dir)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
