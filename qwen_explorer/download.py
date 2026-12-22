#!/usr/bin/env python3
"""Download and verify the pinned Qwen2.5-0.5B Base and Instruct model files.

Each model has about 950 MB of files. Download both modes by default:
    poetry run qwen-download-model

Download one mode:
    poetry run qwen-download-model --mode base
    poetry run qwen-download-model --mode instruct

Verify existing files without using the network:
    poetry run qwen-download-model --mode all --check-only
"""

import argparse
import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from .paths import MODEL_ROOT
from .profiles import MODEL_PROFILES, get_profile


def sha256_of(path):
    """Return the SHA-256 checksum of a file without loading it all into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_existing_files(profile, model_dir):
    """Raise a clear error if any required model file is missing or altered."""
    problems = []
    for filename, expected_hash in profile.files.items():
        path = model_dir / filename
        if not path.is_file():
            problems.append(f"missing: {filename}")
        elif sha256_of(path) != expected_hash:
            problems.append(f"checksum mismatch: {filename}")

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise RuntimeError(
            f"Model check failed for {profile.label} in {model_dir}:\n{details}\n"
            "Run without --check-only to download missing files; "
            "use --force to replace files with mismatched checksums."
        )

    print(f"[{profile.label}] All files in {model_dir} match the pinned SHA-256 checksums.")


def download_or_verify(filename, expected_hash, profile, model_dir, force):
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
            repo_id=profile.repo_id,
            filename=filename,
            revision=profile.revision,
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
    """Parse options, then verify or download the selected model variants."""
    parser = argparse.ArgumentParser(
        description="Download and verify the pinned Qwen2.5-0.5B model files."
    )
    parser.add_argument(
        "--mode",
        choices=("all", *MODEL_PROFILES),
        default="all",
        help="Which model variant to download (default: all, about 1.9 GB total).",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=MODEL_ROOT,
        help=(
            "Root folder for model files. Each mode goes in a subfolder "
            "(default: ./qwen, producing qwen/base and qwen/instruct)."
        ),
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

    root = args.model_root.expanduser().resolve()
    profiles = (
        list(MODEL_PROFILES.values())
        if args.mode == "all"
        else [get_profile(args.mode)]
    )
    try:
        if args.check_only:
            for profile in profiles:
                check_existing_files(profile, root / profile.key)
            return 0

        for profile in profiles:
            model_dir = root / profile.key
            model_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"\n[{profile.label}] Source: https://huggingface.co/{profile.repo_id} "
                f"(revision {profile.revision})"
            )
            for filename, expected_hash in profile.files.items():
                download_or_verify(
                    filename, expected_hash, profile, model_dir, args.force
                )
            check_existing_files(profile, model_dir)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
