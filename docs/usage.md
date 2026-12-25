# Usage

## Requirements

- macOS or Linux (WSL should also work)
- Python 3.13.2, [Poetry](https://python-poetry.org/docs/#installation), and Git
- About 2 GB of free disk space for both model modes and 2–3 GB of RAM per running server
- Internet access for the initial model download

The app runs on the CPU with NumPy; it does not use CUDA or MPS. Docker is optional.

## Install and run

From the repository root:

```bash
poetry install
poetry run qwen-download-model
poetry run qwen-explorer --mode base
```

Open <http://127.0.0.1:8000/> and stop the server with Ctrl+C. Use `--mode instruct` for chat. The first command downloads and verifies both models; to get just one, use `poetry run qwen-download-model --mode base` or `--mode instruct`.

### Docker Compose

```bash
docker compose build
docker compose run --rm qwen-explorer qwen-download-model
docker compose up
```

Compose starts Base mode by default. For Instruct mode:

```bash
QWEN_MODE=instruct docker compose up
```

Models are stored in the `qwen-models` Docker volume, not in the image. See the [Compose file](../docker-compose.yml) for port and volume configuration.

Without Compose, build and run with a named volume:

```bash
docker build -t qwen-model-explorer .
docker run --rm -v qwen-models:/app/qwen qwen-model-explorer qwen-download-model
docker run --rm -p 127.0.0.1:8000:8000 -v qwen-models:/app/qwen qwen-model-explorer
```

Add `-e QWEN_MODE=instruct` to the final `docker run` command for Instruct mode.

## Modes

- **Base** (`--mode base`) continues plain text. It may produce unexpected continuations.
- **Instruct** (`--mode instruct`) uses the Qwen chat template and is intended for chat-style answers. Its Chat tab is available only in this mode.
- One server loads one mode at a time. To compare them, run separate processes on different ports if you have enough memory:

  ```bash
  poetry run qwen-explorer --mode base --port 8000
  poetry run qwen-explorer --mode instruct --port 8001
  ```

In Instruct mode, prompt-based experiments can take an optional assistant prefix. It is placed inside the assistant turn before generation, not appended to the user message.

## Browser experiments

- **Next tokens:** greedily generate up to 5–20 tokens and inspect the continuation token by token.
- **Layer tracing:** view top next-token guesses after the embedding stage and each transformer layer. Step through layers or play the trace; the heatmap compares candidate tokens across layers. This is a Logit Lens probe, not a literal view of the model's thoughts.
- **Custom layers:** toggle transformer blocks to bypass their attention and MLP sublayers, then generate with the remaining layers. In Instruct mode, use **System prompt** for instructions and **Assistant prefix** for the opening text of the reply. Skipping layers changes the model's predictions.
- **Architecture:** explore the operations, tensor shapes, and weight statistics in the model. The first request calculates and caches weight statistics; later requests are faster.
- **Chat (Instruct only):** edit **System prompt** to set instructions for the next reply. The field starts with the default Qwen prompt, and leaving it blank restores that default. The browser sends the prompt with the chat history. When the request exceeds the context budget, older turns are summarized and compacted.

The Architecture view covers token embeddings; each of the 24 transformer layers (RMSNorm, grouped-query attention, RoPE, residuals, and gated MLP); and the final norm and tied vocabulary projection. Its layer selector displays real tensor names, parameter counts, and weight statistics. The first statistics calculation takes about 1.3 seconds on an Apple M2.

Chat's context budget defaults to 8192 tokens (history plus reply). On an Apple M2, approximate decode rates are 18 tokens/s at 2048 tokens, 12 at 4096, 9.6 at 8192, 6.2 at 16384, and 2.7 at 32768. Performance depends on hardware; lowering the budget reduces memory and can improve speed.

## CLI and server options

Run Logit Lens from the terminal:

```bash
poetry run qwen-logit-lens --mode base --prompt "The sun rises in the" --top-k 5
poetry run qwen-logit-lens --mode instruct --prompt "What is the capital of France?" --top-k 5
```

Add `--trace-shapes` to print tensor dimensions during the first forward pass. See all server options with `poetry run qwen-explorer --help`.

| Option | Default | Description |
| --- | --- | --- |
| `--mode` | `base` | Select Base continuation or Instruct chat mode |
| `--model-dir` | `./qwen/<mode>` | Model files for the selected mode |
| `--host` | `127.0.0.1` | Address to listen on |
| `--port` | `8000` | HTTP port |
| `--max-input-tokens` | `4096` | Prompt-token limit |
| `--chat-context-tokens` | `8192` | Chat history and reply budget |
| `--trace-shapes` | off | Print matrix/vector dimensions for the first forward pass |

The implementation converts the original bfloat16 weights to float32 for NumPy. It is CPU-only and slower than optimized inference runtimes, especially for long prompts and contexts.

The UI uses locally served CSS and JavaScript, system fonts, and no analytics or third-party browser requests. The downloader's explicit Hugging Face model download is the only project network access; inference runs offline after download. Requests are processed one at a time because they share a model instance. The implementation currently supports Qwen2 models with tied input/output embeddings.

## Development

```bash
poetry install
poetry run python -m unittest discover -s tests -v
poetry check --lock
```

For detailed HTTP requests and response fields, see the [API reference](api.md).
