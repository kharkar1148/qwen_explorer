# Qwen Model Explorer

A small, readable local inference server for **Qwen2.5 0.5B Base and Instruct**, built with NumPy instead of PyTorch. It includes a browser UI for inspecting how the model changes its next-token predictions across layers, plus a normal token-generation view.

The goal is learning: every matrix operation and generation step is implemented in readable Python.

> **Local demo only:** the server has no authentication or rate limiting and uses Flask's built-in development server. Keep it bound to localhost; do not expose it directly to an untrusted network or use it as a production service.

## Features

- **Two model modes** sharing the same pure-NumPy Qwen2 implementation: **Base** for text continuation and **Instruct** for chat-formatted answers.
- **Pure-NumPy inference** including attention, RMSNorm, RoPE, and KV caching.
- **Interactive browser UI** grouped by use case:
  - **Chat** (Instruct mode only) — a multi-turn chat with streamed replies, per-turn context-budget meters, automatic compaction of older turns into a summary, and per-reply speed metrics.
  - **Experiments** — hands-on ways to probe and steer model behavior:
    - **Layer tracing** — a Logit Lens view with a layer slider, play/pause, final greedy prediction, probability bars, and a heatmap. Best with the Base model; the Instruct model works with an assistant prefix.
    - **Next tokens** — generate up to 5–20 new tokens after the prompt in steps of 5, greedily, and inspect the continuation and individual tokens. Best with the Base model; the Instruct model also works for short replies.
    - **Custom layers** — toggle individual transformer layers on or off (all on by default) and generate 10–20 next tokens using only the selected layers. Best with the Instruct model for probing chat behavior; also works with the Base model.
  - **Theory** — **Architecture**, an interactive layer-by-layer walkthrough of every math operation applied to the input token vectors, with clickable explanations and live shapes for a chosen sequence length.
- **Flask server** serving a Jinja HTML template plus separate static CSS/JS assets, with `/generate`, `/logit-lens`, `/chat`, `/chat/reset`, and `/architecture` API endpoints, generation timings, and token details.
- **CLI Logit Lens** for inspecting a prompt directly from the terminal.
- **Optional shape tracing** for seeing matrix multiplication dimensions during the forward pass.
- **Reproducible model download** pinned to Hugging Face revisions with SHA-256 verification.

## Requirements

- macOS or Linux (developed on macOS; WSL should also work).
- [Docker](https://docs.docker.com/get-docker/) (optional; only if you want to run with Docker instead of manually).
- For manual runs: [pyenv](https://github.com/pyenv/pyenv), [Poetry](https://python-poetry.org/docs/#installation), and Git.
- Python **3.13.2** (also set in `.python-version`).
- About **2 GB of free disk space** for both model modes, and **2–3 GB of RAM** per running server.
- An internet connection for the initial model downloads.

This project runs on the CPU with NumPy; it does not use CUDA or MPS acceleration.

## Quick start

Clone the repository and run commands from its root. You can use **Docker** or run it **manually** with Poetry; both serve the same app and API.

### Run with Docker

The image contains the code and dependencies, not the model weights. Models are stored in a Docker volume (`qwen-models`) or mounted from `./qwen`.

With Docker Compose:

```bash
# Build the image and download + verify both models into the qwen-models volume (about 1.9 GB).
docker compose build
docker compose run --rm qwen-explorer qwen-download-model

# Start the Base model, published on localhost at http://127.0.0.1:8000/.
docker compose up

# Or start the Instruct model, optionally on another host port.
QWEN_MODE=instruct docker compose up
QWEN_MODE=instruct QWEN_HTTP_PORT=8001 docker compose up
```

Without Compose:

```bash
docker build -t qwen-model-explorer .

# Download models into a named volume (one time).
docker run --rm -v qwen-models:/app/qwen qwen-model-explorer qwen-download-model

# Start Base or Instruct.
docker run --rm -p 127.0.0.1:8000:8000 -v qwen-models:/app/qwen qwen-model-explorer
docker run --rm -p 127.0.0.1:8000:8000 -e QWEN_MODE=instruct -v qwen-models:/app/qwen qwen-model-explorer
```

To reuse models you already downloaded manually into `./qwen`, bind-mount that folder instead:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/qwen:/app/qwen" qwen-model-explorer
```

Other CLI commands are available through the same image, for example:

```bash
docker compose run --rm qwen-explorer qwen-logit-lens --prompt "The sun rises in the"
```

### Run manually with Poetry

```bash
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

The Qwen model weights and tokenizer are separate third-party materials, not covered by this repository's MIT license. The upstream Qwen2.5 Base and Instruct model repositories identify their materials as Apache-2.0. Review the [Base model card](https://huggingface.co/Qwen/Qwen2.5-0.5B), [Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), and their [Apache-2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE) for applicable terms. This repository downloads the files at runtime rather than redistributing them; if you redistribute those files, include the required license and upstream notices. “Qwen” is used to identify the compatible upstream models; this project is not an official Qwen/Alibaba Cloud project.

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
- The prompt-based tabs (Layer tracing, Next tokens, and Custom layers) expose an optional **Assistant prefix** field in Instruct mode. Text entered there is placed *inside* the assistant turn (for example `The` after `<|im_start|>assistant\n`), so Logit Lens traces the token that follows it and generation continues from it. This is different from appending text to the user prompt.
- **Chat** is only shown in Instruct mode. It sends the full alternating user/assistant history through the Qwen chat template, streams the reply, and reuses the previous turn's KV cache for the matching token prefix so follow-up turns do not reprocess the whole conversation.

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

### Custom layers

The **Custom layers** tab lets you experiment with which transformer blocks actually run:

- All 24 layers are switched on by default. Click layer buttons to toggle individual layers, or use **Select all** / **Clear**.
- Skipped layers are bypassed completely: their attention and MLP sublayers are not executed, and the residual stream passes through unchanged. Selected layers still run in their original order.
- Choose **10, 15, or 20** new tokens (greedy decoding). The response shows the continuation, individual tokens, and how many layers ran.
- Skipping layers changes the model's predictions; the output is not expected to match the full model.

### Chat (Instruct mode)

The **Chat** tab is available when the server runs with `--mode instruct`.

- Type a message, choose a maximum reply length (`64` to `1024` tokens), and optionally pick a temperature. Replies stream into the conversation as they are generated.
- A **context budget meter** at the top of the chat shows the current consumed / total tokens and percentage. It fills as the prompt is processed and after the reply is added.
- **Each turn** also shows its own context line and progress bar: `Turn context: prompt + reply = used / budget tokens (%)`, along with generated tokens, decode speed, reused prompt tokens, and compaction time when applicable.
- The whole conversation is tracked in the browser and sent on each turn. When history plus the next reply would exceed the budget, the server **compacts** the conversation: the oldest complete user/assistant turns are summarized by the model into a bounded summary, the recent turns are kept verbatim, and the compacted prompt is rebuilt. The summary is carried forward in the system message on later turns. Compaction happens in the same cached conversation (so it does not re-prefill the whole history), and it leaves headroom for the following turns.
- A **Compacted earlier conversation** card appears above the messages with the summary's token count and a collapsible view of the summary text. The compacted bubbles are removed from the active chat, and the reply notes how many older messages were compacted.
- **Clear chat** empties the conversation, resets the summary, and clears the server-side cache.

#### Suggested context size and speed

The chat budget is controlled by `--chat-context-tokens` (default **8192** tokens, including history and the reply). Single-token decode slows down as the KV cache grows. Measured on an Apple M2 (8 cores, NumPy float32, this repo's forward pass):

| Context length | Decode speed |
| --- | --- |
| 2,048 tokens | ~18 tokens/s |
| 4,096 tokens | ~12 tokens/s |
| 8,192 tokens | ~9.6 tokens/s |
| 16,384 tokens | ~6.2 tokens/s |
| 32,768 tokens | ~2.7 tokens/s |

For at least **4–5 generated tokens per second**, keep the chat budget at or below **16,384 tokens** (about 6 tokens/s here). **8192** is the default because it keeps a comfortable margin above 5 tokens/s and limits memory use. On slower CPUs, lower it further. Note that loading a large existing history for the first time (or rebuilding after compaction) is a prompt/prefill pass and is slower than 1-token-at-a-time decoding. Compaction keeps only a small slice of recent turns verbatim so that rebuild stays quick, and summarization stops early at the end-of-turn token (and reuses the cached conversation prefix when available).

### Architecture

The **Architecture** tab shows the operations applied to the input token vectors, stage by stage:

- **Input & embedding** — token IDs to `[T, hidden]` vectors.
- **Transformer layer ×24** — RMSNorm, Q/K/V projections (including the grouped-query 14:2 ratio), RoPE, causal masking, attention scores, softmax, weighted value sum, output projection and residual, then the gated MLP (gate/up projections, SiLU, elementwise multiply, down projection, residual).
- **Final norm & output** — final RMSNorm, tied vocabulary projection, and softmax/sampling.

Use the input-token (`T`) field to change the sequence length: every operation's input/output shapes update from the model config. Use the layer slider or numbered layer grid to step through layers 1–24. Because all layers share the same graph, selecting a layer shows what actually differs — its real tensor prefix, parameter count, and weight statistics (RMS, mean |weight|, max |weight|) computed from the loaded weights, plus per-operation weight RMS values in the cards and a tensor weight box in the detail panel. The first `/architecture` request computes and caches these statistics (about 1.3 s on an M2); later requests are instant. Click any operation card to open a side panel with its plain-language meaning, formula, shapes, and model-specific notes (for example `ε`, `rope_theta`, head counts, and vocabulary size).

## API

The server binds to `127.0.0.1:8000` by default. It has no authentication or rate limiting, so keep it on localhost unless you add protection.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive browser UI |
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/generate` | Generate a continuation from a prompt |
| `POST` | `/logit-lens` | Return layer-wise top next-token guesses |
| `POST` | `/chat` | Multi-turn Instruct chat, streamed as NDJSON by default |
| `POST` | `/chat/reset` | Forget the cached chat prefix |
| `GET` | `/architecture` | Model dimensions and the layer-by-layer operation graph |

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
- `layers` (optional): list of 1-based transformer layer numbers to run, for example `[1, 2, 5, 24]`. Omitted layers are skipped completely so the residual stream passes through unchanged. Defaults to all layers when omitted; an empty list or out-of-range value is rejected. The response's `layers` field reports the layers that ran.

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

### Chat API

`/chat` works only when the server runs with `--mode instruct`. Request fields:

- `messages` (required): non-empty list alternating `user` and `assistant` messages, starting and ending with a `user` message. Each item is `{"role": "user" | "assistant", "content": "..."}`. Send the uncompacted recent turns here; older compacted turns are represented by `summary`.
- `summary` (optional, default `""`): compacted context from earlier turns. When present it is appended to the system message and carried forward. Re-send the `summary` returned by the previous response.
- `max_new_tokens` (optional, default `256`): integer from 1 to 2048.
- `temperature` (optional, default `0.7`): 0 to 2. Use `0` for greedy selection.
- `top_p` (optional, default `0.9`): greater than 0 and at most 1.
- `stream` (optional, default `true`): when true, the response is newline-delimited JSON (NDJSON). Possible events in order: `{"type":"compact","summary":...,"summary_tokens":...,"compacted_messages":...}` when older turns were compacted, `{"type":"start","prompt_tokens":...,"max_context_tokens":...,"summary":...,"summary_tokens":...,"compacted_messages":...,"cached_prompt_tokens":...,"max_new_tokens":...}` right before reply decoding, zero or more `{"type":"token","text":"..."}` events, then one `{"type":"done", ...}` event. When false, the full result is returned as one JSON object.

When history plus the requested reply would exceed the configured chat budget, the server compacts older complete turns: it asks the model to summarize them (plus any prior `summary`) into a bounded summary, keeps only recent turns verbatim, and includes the new summary in the system message. The summarization turn reuses the cached conversation prefix when possible. If even the latest user message plus the reply cannot fit, the request fails with a clear error.

The `done`/non-stream result includes `text`, `prompt_tokens`, `generated_tokens`, `kept_messages` (recent uncompacted history actually sent), `summary`, `summary_tokens`, `compacted_messages` (number of older messages folded into `summary` this request), `metrics`, `max_context_tokens`, and `context_tokens`. Metrics include `cached_prompt_tokens` (prefix reused from the previous turn), `compaction_ms` (time spent summarizing when compaction ran), and the same timing/speed fields as `/generate`.

```bash
# Stream a reply (no -N needed; NDJSON lines arrive as tokens are generated).
curl -N http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_new_tokens":64,"temperature":0}'

# Non-streaming request for the full JSON result.
curl http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"max_new_tokens":32,"stream":false}'

# Clear the cached chat prefix.
curl -X POST http://127.0.0.1:8000/chat/reset
```

Send the previous `summary`, `kept_messages` plus the new assistant reply and next user message on each turn to keep the server's prefix cache reusable.

When compaction runs, the server returns a new `summary` and a shorter `kept_messages` list. Replace your local history with `kept_messages` and send `summary` on later turns.

```bash
# Compaction example: the server folds older turns into summary when the budget is crossed.
curl -N http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."},{"role":"user","content":"New question"}],"summary":"","max_new_tokens":128}'
```

### Architecture API

```bash
curl 'http://127.0.0.1:8000/architecture?tokens=8'
```

`tokens` is optional (default `8`), an integer from 1 to the model's context limit. The response includes `model_name`, `dimensions`, `sequence_length`, `stages` (`embedding`, `layer`, `output`), `layers` (24 layer entries), and `global_ops`. Each stage has `id`, `label`, `repeat`, `note`, and an `ops` list. Each operation has `id`, `name`, `category`, `short`, `formula`, `input_shape`, `output_shape`, `summary`, `detail`, and `tip`, with shapes already resolved for `tokens`. Each `layers` entry has `layer`, `prefix`, `parameter_count`, aggregate weight statistics, and per-operation tensor names, shapes, and stats (`weight_name`, `weight_shape`, `weight_rms`, `weight_abs_mean`, `weight_max_abs`, and bias fields where present). With the loaded model these come from the real float32 weights.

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
| `--chat-context-tokens` | `8192` | Chat history + reply token budget (use up to `16384` for ≥5 tokens/s on an M2) |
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
- **No third-party browser requests:** the UI uses locally served CSS/JS and system fonts only — no Google Fonts, CDNs, analytics, or external assets. `/architecture` metadata is local, and Flask sends a self-only Content-Security-Policy plus `Referrer-Policy: no-referrer`. The only network access in the project is the explicit `qwen-download-model` CLI fetching pinned model files from Hugging Face; inference runs fully offline once downloaded.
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
│   ├── architecture.py            # Architecture tab operation metadata and shapes
│   ├── download.py                # Pinned downloader + checksum verification
│   ├── logit_lens.py              # Terminal Logit Lens utility
│   ├── model.py                   # Pure-NumPy Qwen2 inference and Logit Lens
│   ├── paths.py                   # Shared project paths
│   ├── profiles.py                # Base/Instruct pins and chat template
│   ├── server.py                  # Flask app, API routes, and CLI entry point
│   ├── templates/
│   │   └── index.html             # Jinja page template for the browser UI
│   └── static/
│       ├── app.js                 # Interactive browser UI logic
│       └── styles.css             # Browser UI styles
├── tests/
│   └── test_smoke.py              # Model-free API and UI smoke tests
├── Dockerfile                     # Python 3.13.2 image for the app and CLIs
├── docker-compose.yml             # Optional Compose service with model volume
├── docker-entrypoint.sh           # Default server command and CLI pass-through
├── .dockerignore                  # Keeps model weights out of the build context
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
| `docker compose up` | Start the Base model server from the Docker image |
| `QWEN_MODE=instruct docker compose up` | Start the Instruct model server from the Docker image |
| `docker compose run --rm qwen-explorer qwen-download-model` | Download and verify models into the Docker volume |

## Development and testing

```bash
poetry install
poetry run python -m unittest discover -s tests -v
poetry check --lock
```

## License

Code in this repository is released under the [MIT License](LICENSE). The Qwen2.5-0.5B Base and Instruct models are downloaded separately and are subject to their own [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE). This project is not affiliated with the Qwen team.
