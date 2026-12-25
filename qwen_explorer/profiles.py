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


def format_prompt(prompt, mode, assistant_prefix="", *, system_prompt=""):
    """Apply prompt formatting; Instruct can prefill the assistant's turn.

    assistant_prefix is placed after the Instruct assistant header, so the
    model's next-token prediction continues after that text. Base mode expects
    plain continuation text. Instruct uses its default system prompt when
    system_prompt is blank.
    """
    if not isinstance(assistant_prefix, str):
        raise ValueError("assistant_prefix must be a string.")
    if not isinstance(system_prompt, str):
        raise ValueError("system_prompt must be a string.")
    system_prompt = system_prompt.strip()
    profile = get_profile(mode)
    if profile.system_prompt is None:
        if assistant_prefix:
            raise ValueError("assistant_prefix is only supported in instruct mode.")
        if system_prompt:
            raise ValueError("system_prompt is only supported in instruct mode.")
        return prompt
    # This mirrors the simple text-only Qwen2.5 Instruct chat template.
    return (
        f"<|im_start|>system\n{system_prompt or profile.system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )


def validate_chat_messages(messages):
    """Validate an Instruct chat history and return clean role/content pairs.

    Messages must be a non-empty list alternating user and assistant, starting
    and ending with a user message (the message being answered).
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError('"messages" must be a non-empty list of chat messages.')
    cleaned = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Each chat message must be an object with role and content.")
        role = message.get("role")
        content = message.get("content")
        expected_role = "user" if index % 2 == 0 else "assistant"
        if role not in ("user", "assistant"):
            raise ValueError('Each chat message role must be "user" or "assistant".')
        if role != expected_role:
            raise ValueError(
                "Chat messages must alternate user and assistant, starting with user."
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Each chat message needs non-empty string content.")
        cleaned.append({"role": role, "content": content.strip()})
    if len(cleaned) % 2 == 0:
        raise ValueError("The last chat message must be from the user.")
    return cleaned


def format_chat(messages, mode, summary="", system_prompt=""):
    """Apply the multi-turn Qwen chat template for Instruct chat mode.

    A blank system_prompt uses the model profile's default. A summary of
    earlier turns is appended to the selected system prompt.
    """
    if not isinstance(summary, str):
        raise ValueError("summary must be a string.")
    if not isinstance(system_prompt, str):
        raise ValueError("system_prompt must be a string.")
    profile = get_profile(mode)
    if profile.system_prompt is None:
        raise ValueError("Chat mode is only supported with --mode instruct.")
    cleaned = validate_chat_messages(messages)
    system_content = system_prompt.strip() or profile.system_prompt
    summary = summary.strip()
    if summary:
        system_content += f"\n\nSummary of earlier conversation:\n{summary}"
    parts = [f"<|im_start|>system\n{system_content}<|im_end|>\n"]
    for message in cleaned:
        parts.append(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        )
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def trim_chat_messages(messages, mode, max_context_tokens, max_new_tokens,
                       count_tokens, headroom=0):
    """Drop oldest complete turns until the chat fits its token budget.

    count_tokens is a callable returning the token count of a formatted prompt.
    When trimming is needed, enough old turns are removed to leave headroom
    tokens free so the following turns can reuse the cached prefix instead of
    rebuilding the prompt on every message.
    """
    cleaned = validate_chat_messages(messages)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    if max_new_tokens >= max_context_tokens:
        raise ValueError(
            f"max_new_tokens ({max_new_tokens}) must be smaller than the "
            f"{max_context_tokens}-token chat context."
        )
    kept = list(cleaned)
    prompt_tokens = count_tokens(format_chat(kept, mode))
    trimmed = 0
    if prompt_tokens + max_new_tokens <= max_context_tokens:
        return kept, 0, prompt_tokens

    # Leave room for the reply plus future turns before rebuilding the cache.
    target = max_context_tokens - max_new_tokens - headroom
    while len(kept) > 1 and prompt_tokens > target:
        kept = kept[2:]
        trimmed += 2
        prompt_tokens = count_tokens(format_chat(kept, mode))
    if prompt_tokens + max_new_tokens > max_context_tokens:
        raise ValueError(
            f"The latest message is {prompt_tokens} tokens; with a "
            f"{max_new_tokens}-token reply it exceeds the {max_context_tokens}-token "
            "chat context. Shorten the message, lower max_new_tokens, or start the "
            "server with a larger --chat-context-tokens value."
        )
    return kept, trimmed, prompt_tokens
