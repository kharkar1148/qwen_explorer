# Qwen Model Explorer

A small, readable local inference server for **Qwen2.5 0.5B Base and Instruct**, built with NumPy instead of PyTorch. It includes a browser UI for inspecting how the model changes its next-token predictions across layers, plus a normal token-generation view.

The goal is learning: every matrix operation and generation step is implemented in readable Python.

## Features

- **Two model modes** sharing the same pure-NumPy Qwen2 implementation: **Base** for text continuation and **Instruct** for chat-formatted answers.
- **Pure-NumPy inference** including attention, RMSNorm, RoPE, and KV caching.
- **Interactive browser UI** with two separate tabs:
  - **Layer tracing** — a Logit Lens view with a layer slider, play/pause, final greedy prediction, probability bars, and a heatmap.
  - **Next tokens** — generate up to 5–20 new tokens after the prompt in steps of 5, greedily, and inspect the continuation and individual tokens.
- **HTTP API** with `/generate` and `/logit-lens` endpoints, generation timings, and token details.
- **CLI Logit Lens** for inspecting a prompt directly from the terminal.
- **Optional shape tracing** for seeing matrix multiplication dimensions during the forward pass.
- **Reproducible model download** pinned to Hugging Face revisions with SHA-256 verification.

## Requirements

- macOS or Linux (developed on macOS; WSL should also work).
- [pyenv](https://github.com/pyenv/pyenv), [Poetry](https://python-poetry.org/docs/#installation), and Git.
- Python **3.13.2** (also set in `.python-version`).
- About **2 GB of free disk space** for both model modes, and **2–3 GB of RAM** per running server.
- An internet connection for the initial model downloads.

This project runs on the CPU with NumPy; it does not use CUDA or MPS acceleration.

## Quick start

Clone the repository and run these commands from its root:

```bash
git clone <repository-url> qwen-model-explorer
cd qwen-model-explorer

# Select Python 3.13.2 and create the Poetry environment.
pyenv install -s 3.13.2
pyenv local 3.13.2
poetry env use "$(pyenv which python)"
poetry install

# Download and verify Base and Instruct into qwen/base and qwen/instruct (about 1.9 GB).
poetry run qwen-download-model

# Start either mode.
poetry run qwen-explorer --mode base
# or
poetry run qwen-explorer --mode instruct
```

Open **http://127.0.0.1:8000/** in a browser. Stop the server with **Ctrl+C**. The default mode is `base` if `--mode` is omitted.

`poetry run python -m qwen_explorer` is equivalent to `poetry run qwen-explorer`.

If the model files already exist in `qwen/base/` or `qwen/instruct/`, the downloader verifies them and skips downloading matching files.

## Model download

The repository does not commit model weights. The bundled `qwen-download-model` command downloads only the three runtime files for each pinned Hugging Face model:

| Mode | Hugging Face model | Pinned revision |
| --- | --- | --- |
| `base` | [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `instruct` | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` |

Each model uses the same three files:

| File | Purpose |
| --- | --- |
| `config.json` | Model dimensions, layer count, and hyperparameters |
| `tokenizer.json` | Converts text to token IDs and back (shared tokenizer between modes) |
| `model.safetensors` | Trained model weights (about 949 MB per mode) |

Files are saved under `qwen/base/` and `qwen/instruct/`. Every file is checked against a pinned SHA-256 checksum after download.

```bash
# Download or repair both modes.
poetry run qwen-download-model

# Download only one mode to save disk space.
poetry run qwen-download-model --mode base
poetry run qwen-download-model --mode instruct

# Verify local files without downloading.
poetry run qwen-download-model --mode all --check-only

# Redownload files whose checksums do not match.
poetry run qwen-download-model --mode instruct --force

# Download into another root folder (creates ./my-models/base and ./my-models/instruct).
poetry run qwen-download-model --mode base --model-root ./my-models
```

`--mode` is required when choosing one model; `--check-only` and `--force` apply to the selected mode or `all`.

If you use a custom model folder, pass its exact path to `qwen-explorer` or `qwen-logit-lens` with `--model-dir`.

## Model modes

- **Base (`--mode base`)** keeps your prompt as plain text and predicts a continuation. This is the default and matches the original behavior.
- **Instruct (`--mode instruct`)** loads the Instruct weights, applies the Qwen chat template automatically (`system` message, `user` message, then an `assistant` start), and stops at its `<|im_end|>` token. Both Logit Lens and generation receive the formatted prompt; the formatted system and user tokens are included in `prompt_tokens`.
- Both Instruct tabs expose an optional **Assistant prefix** field. Text entered there is placed *inside* the assistant turn (for example `The` after `<|im_start|>assistant\n`), so Logit Lens traces the token that follows it and generation continues from it. This is different from appending text to the user prompt.

The browser header shows the active mode. One server loads one mode at a time. To compare modes, you can run two servers on different ports if you have enough RAM:

```bash
poetry run qwen-explorer --mode base --port 8000
poetry run qwen-explorer --mode instruct --port 8001
```

## Using the browser UI

### Layer tracing

Enter a prompt and select how many guesses to show per layer. The UI displays the last prompt position's next-token guesses at the embedding stage and after each transformer layer.

- Use the **slider** or **arrow buttons** to move between layers.
- Press **Play** to step through layers automatically.
- **Final layer · greedy prediction** shows the final layer's highest-probability token.
- The **heatmap** compares candidate tokens across layers. Click a row to inspect that layer above it.
- A dash in the heatmap means a token was not in that layer's displayed top-k; its probability is not necessarily zero.

A Logit Lens result is a probe: it applies the model's final RMSNorm and output head to an intermediate vector. Intermediate predictions are useful for exploration, but they are not literally the model's thoughts.

### Next tokens

Enter a prompt and choose a maximum of **5, 10, 15, or 20 new tokens** to generate. The limit counts tokens produced after the prompt, not the prompt itself; generation can still stop earlier when the model emits its end token. This tab uses the normal generation path with greedy decoding (`temperature=0`) and does not collect layer traces.

## API

The server binds to `127.0.0.1:8000` by default. It has no authentication or rate limiting, so keep it on localhost unless you add protection.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive browser UI |
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/generate` | Generate a continuation from a prompt |
| `POST` | `/logit-lens` | Return layer-wise top next-token guesses |

### Generate tokens

```bash
curl http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The sun rises in the","max_new_tokens":50}'
```

Request fields:

- `prompt` (required): non-empty string.
- `max_new_tokens` (optional, default `128`): integer from 1 to 2048.
- `temperature` (optional, default `0.7`): 0 to 2. Use `0` for greedy selection.
- `top_p` (optional, default `0.9`): greater than 0 and at most 1.
- `assistant_prefix` (optional, Instruct mode only): text placed inside the assistant turn before generation, for example `"The"`. Rejected in Base mode.

For example, to continue from an assistant prefix in Instruct mode:

```bash
curl http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"what is the capital of tanzania","assistant_prefix":"The","max_new_tokens":20,"temperature":0}'
```

In Instruct mode, the server wraps the prompt in the Qwen chat template automatically. `text` is the assistant's continuation, and `prompt_tokens` includes the template tokens.

The response contains `text`, `prompt_tokens`, `generated_tokens`, `metrics`, and `tokens`. Each item in `tokens` has the token ID and its decoded text. Metrics include time to first token, prompt processing time, prompt throughput, decode time, generated tokens per second, and total time.

The server does not stream tokens; the response is sent after generation finishes.

### Logit Lens API

```bash
curl http://127.0.0.1:8000/logit-lens \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The sun rises in the","top_k":5}'
```

`top_k` must be an integer from 1 to 10. In Instruct mode, you can also pass `"assistant_prefix":"The"` to trace the token that follows `The` inside the assistant turn. The response contains `prompt_tokens`, `assistant_prefix`, `elapsed_ms`, and a `layers` list covering `embeddings` and each transformer layer. Each layer contains `top_tokens` with `token_id`, `token`, and `probability`.

## Terminal Logit Lens

```bash
poetry run qwen-logit-lens --prompt "The sun rises in the" --top-k 5
poetry run qwen-logit-lens --mode instruct --prompt "What is the capital of France?" --top-k 5
poetry run qwen-logit-lens --mode instruct --prompt "The sun rises in the" \
  --assistant-prefix "The sun rises in the" --top-k 5
```

Add `--trace-shapes` to print tensor dimensions during the forward pass.

## Server options

```bash
poetry run qwen-explorer --help
```

| Option | Default | Description |
| --- | --- | --- |
| `--mode` | `base` | Select `base` continuation or `instruct` chat-formatted mode |
| `--model-dir` | `./qwen/<mode>` | Exact folder with the selected model files |
| `--host` | `127.0.0.1` | Address to listen on |
| `--port` | `8000` | HTTP port |
| `--max-input-tokens` | `4096` | Prompt-token limit |
| `--trace-shapes` | off | Print matrix/vector dimensions for the first forward pass |

## How inference works

1. The tokenizer converts the prompt into token IDs.
2. The embedding table maps each ID to a vector.
3. Each transformer layer applies attention and a feed-forward block.
4. The final RMSNorm and tied output embedding produce one score per vocabulary token.
5. A token is selected, appended to the sequence, and processed with the cached key/value vectors until generation stops.

The implementation loads the original bfloat16 weights and converts them to float32 for broad NumPy compatibility. NumPy inference is CPU-only here and slower than optimized runtimes, but it makes the calculations inspectable. Expect slower generation on larger prompts or machines with less available memory.

## Important notes

- **Base** continues text and may produce quiz-like or unexpected continuations. **Instruct** follows the Qwen chat format and is the mode to use for answers.
- In Instruct mode, Logit Lens shows predictions after the formatted system and user messages, so its prompt-token count is larger than the visible prompt.
- Requests are processed one at a time because they share one model instance.
- Only Qwen2 models with tied input/output embeddings are supported by the current implementation.
- Model files are not part of this repository; they are downloaded directly from Hugging Face under the Qwen models' Apache 2.0 license.

## Project structure

```text
.
├── qwen/                          # Downloaded model files (ignored by Git)
│   ├── base/                      # Qwen2.5-0.5B Base
│   └── instruct/                  # Qwen2.5-0.5B Instruct
├── qwen_explorer/                 # Installable application package
│   ├── __init__.py
│   ├── __main__.py                # `python -m qwen_explorer` entry point
│   ├── download.py                # Pinned downloader + checksum verification
│   ├── logit_lens.py              # Terminal Logit Lens utility
│   ├── model.py                   # Pure-NumPy Qwen2 inference and Logit Lens
│   ├── paths.py                   # Shared project paths
│   ├── profiles.py                # Base/Instruct pins and chat template
│   ├── server.py                  # HTTP API, server, and browser entry point
│   └── ui.py                      # Interactive browser UI
├── tests/
│   └── test_smoke.py              # Model-free API and UI smoke tests
├── .github/workflows/ci.yml       # Syntax, metadata, and smoke tests
├── .python-version                # Python 3.13.2
├── pyproject.toml                 # Poetry package metadata and CLI commands
└── README.md
```

## Commands

| Command | Purpose |
| --- | --- |
| `poetry run qwen-download-model` | Download and verify Base and Instruct into `qwen/` |
| `poetry run qwen-download-model --mode instruct` | Download only the Instruct model |
| `poetry run qwen-explorer --mode base` | Start the local server with the Base model |
| `poetry run qwen-explorer --mode instruct` | Start the local server with the Instruct model |
| `poetry run qwen-logit-lens --mode instruct --prompt "..."` | Run the terminal Logit Lens with Instruct formatting |
| `poetry run python -m qwen_explorer --mode instruct` | Alternative way to start the server |

## Development and testing

```bash
poetry install
poetry run python -m unittest discover -s tests -v
poetry check --lock
```

## License

Code in this repository is released under the [MIT License](LICENSE). The Qwen2.5-0.5B Base and Instruct models are downloaded separately and are subject to their own [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE). This project is not affiliated with the Qwen team.
