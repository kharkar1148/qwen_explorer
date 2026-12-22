# Qwen Model Explorer

A small, readable local inference server for **Qwen2.5 0.5B**, built with NumPy instead of PyTorch. It includes a browser UI for inspecting how the model changes its next-token predictions across layers, plus a normal token-generation view.

The goal is learning: every matrix operation and generation step is implemented in readable Python.

## Features

- **Pure-NumPy inference** for Qwen2.5 0.5B, including attention, RMSNorm, RoPE, and KV caching.
- **Interactive browser UI** with two separate tabs:
  - **Layer tracing** — a Logit Lens view with a layer slider, play/pause, final greedy prediction, probability bars, and a heatmap.
  - **Next tokens** — generate 1–10 tokens greedily and inspect the continuation and individual tokens.
- **HTTP API** with `/generate` and `/logit-lens` endpoints, generation timings, and token details.
- **CLI Logit Lens** for inspecting a prompt directly from the terminal.
- **Optional shape tracing** for seeing matrix multiplication dimensions during the forward pass.
- **Reproducible model download** pinned to a Hugging Face revision with SHA-256 verification.

## Requirements

- macOS or Linux (developed on macOS; WSL should also work).
- [pyenv](https://github.com/pyenv/pyenv), [Poetry](https://python-poetry.org/docs/#installation), and Git.
- Python **3.13.2** (also set in `.python-version`).
- About **1 GB of free disk space** for the model and **2–3 GB of RAM** while running.
- An internet connection for the initial model download.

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

# Download and verify the model into ./qwen (about 950 MB).
poetry run qwen-download-model

# Start the local server.
poetry run qwen-explorer
```

Open **http://127.0.0.1:8000/** in a browser. Stop the server with **Ctrl+C**.

`poetry run python -m qwen_explorer` is equivalent to `poetry run qwen-explorer`.

If the model is already in `qwen/` inside the project, the downloader verifies the existing files and skips downloading them.

## Model download

The repository does not commit model weights. The bundled `qwen-download-model` command (implemented in `qwen_explorer/download.py`) downloads only the three files needed at runtime from the pinned Hugging Face dataset [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B):

| File | Purpose |
| --- | --- |
| `config.json` | Model dimensions, layer count, and hyperparameters |
| `tokenizer.json` | Converts text to token IDs and back |
| `model.safetensors` | Trained model weights (about 949 MB) |

The files are saved to `qwen/` by default. Each file is checked against a SHA-256 checksum after download. The downloader pins Hugging Face revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.

```bash
# Download or repair missing/corrupt files.
poetry run qwen-download-model

# Verify local files without downloading.
poetry run qwen-download-model --check-only

# Redownload a file whose checksum does not match.
poetry run qwen-download-model --force

# Download to another folder.
poetry run qwen-download-model --model-dir ./my-model
```

If you use a different model folder, pass `--model-dir` to `qwen-explorer` and `qwen-logit-lens`.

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

Enter a prompt and choose how many tokens to generate (1–10). This tab uses the normal generation path with greedy decoding (`temperature=0`) and does not collect layer traces.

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

The response contains `text`, `prompt_tokens`, `generated_tokens`, `metrics`, and `tokens`. Each item in `tokens` has the token ID and its decoded text. Metrics include time to first token, prompt processing time, prompt throughput, decode time, generated tokens per second, and total time.

The server does not stream tokens; the response is sent after generation finishes.

### Logit Lens API

```bash
curl http://127.0.0.1:8000/logit-lens \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The sun rises in the","top_k":5}'
```

`top_k` must be an integer from 1 to 10. The response contains `prompt_tokens`, `elapsed_ms`, and a `layers` list covering `embeddings` and each transformer layer. Each layer contains `top_tokens` with `token_id`, `token`, and `probability`.

## Terminal Logit Lens

```bash
poetry run qwen-logit-lens --prompt "The sun rises in the" --top-k 5
```

Add `--trace-shapes` to print tensor dimensions during the forward pass.

## Server options

```bash
poetry run qwen-explorer --help
```

| Option | Default | Description |
| --- | --- | --- |
| `--model-dir` | `./qwen` | Folder with the model files |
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

- The default model is **Qwen2.5-0.5B Base**, not the Instruct version. It continues text and may produce quiz-like or unexpected continuations; it is not a chat assistant.
- Requests are processed one at a time because they share one model instance.
- Only Qwen2 models with tied input/output embeddings are supported by the current implementation.
- The model files are not part of this repository; they are downloaded directly from Hugging Face under the Qwen model's Apache 2.0 license.

## Project structure

```text
.
├── qwen/                          # Downloaded model files (ignored by Git)
├── qwen_explorer/                 # Installable application package
│   ├── __init__.py
│   ├── __main__.py                # `python -m qwen_explorer` entry point
│   ├── download.py                # Pinned downloader + checksum verification
│   ├── logit_lens.py              # Terminal Logit Lens utility
│   ├── model.py                   # Pure-NumPy Qwen2 inference and Logit Lens
│   ├── paths.py                   # Shared project paths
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
| `poetry run qwen-download-model` | Download and verify the model into `qwen/` |
| `poetry run qwen-explorer` | Start the local server and browser UI |
| `poetry run qwen-logit-lens --prompt "..."` | Run the terminal Logit Lens |
| `poetry run python -m qwen_explorer` | Alternative way to start the server |

## Development and testing

```bash
poetry install
poetry run python -m unittest discover -s tests -v
poetry check --lock
```

## License

Code in this repository is released under the [MIT License](LICENSE). The Qwen2.5-0.5B model is downloaded separately and is subject to its own [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE). This project is not affiliated with the Qwen team.
