"""Pinned model profiles and prompt formatting for Base and Instruct modes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    """Metadata needed to download and format one model variant."""

    key: str
    label: str
    repo_id: str
    revision: str
    files: dict[str, str]
    system_prompt: str | None = None


# Each profile is pinned to an exact Hugging Face revision and file hashes.
MODEL_PROFILES = {
    "base": ModelProfile(
        key="base",
        label="Base",
        repo_id="Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        files={
            "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        },
    ),
    "instruct": ModelProfile(
        key="instruct",
        label="Instruct",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        files={
            "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        },
        system_prompt="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    ),
}


def get_profile(mode):
    """Return the model profile for a mode name, or raise a clear error."""
    try:
        return MODEL_PROFILES[mode]
    except KeyError as error:
        choices = ", ".join(MODEL_PROFILES)
        raise ValueError(f"Unknown mode {mode!r}. Choose one of: {choices}.") from error


def format_prompt(prompt, mode, assistant_prefix=""):
    """Apply prompt formatting; Instruct can prefill the assistant's turn.

    assistant_prefix is placed after the Instruct assistant header, so the
    model's next-token prediction continues after that text. Base mode expects
    plain continuation text and rejects an assistant prefix.
    """
    if not isinstance(assistant_prefix, str):
        raise ValueError("assistant_prefix must be a string.")
    profile = get_profile(mode)
    if profile.system_prompt is None:
        if assistant_prefix:
            raise ValueError("assistant_prefix is only supported in instruct mode.")
        return prompt
    # This mirrors the simple text-only Qwen2.5 Instruct chat template.
    return (
        f"<|im_start|>system\n{profile.system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )
