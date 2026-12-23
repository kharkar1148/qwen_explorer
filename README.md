# Qwen Model Explorer

A local, CPU-only Qwen2.5-0.5B playground built with NumPy. Chat with the Instruct model, inspect next-token predictions across layers, skip layers, and explore the model architecture.

## Demo

![Qwen Model Explorer chat interface](demo/main_ui.png)

![Custom-layer experiment](demo/layer_control.png)

## Quick start

Requires Python 3.13 and Poetry. The first run downloads the model files from Hugging Face (about 1.9 GB for both modes).

```bash
poetry install
poetry run qwen-download-model
poetry run qwen-explorer --mode instruct
```

Open <http://127.0.0.1:8000/>. Choose `--mode base` for text continuation, or `--mode instruct` for chat. To download only one model, run `poetry run qwen-download-model --mode base` or `--mode instruct`.

### Docker

```bash
docker compose build
docker compose run --rm qwen-explorer qwen-download-model
docker compose up
```

Set `QWEN_MODE=instruct` to run chat mode. More setup options are in [Usage](docs/usage.md).

> **Local demo only:** the server has no authentication or rate limiting. Keep it bound to localhost; do not expose it directly to an untrusted network or use it as a production service.

## More documentation

- [Usage and experiments](docs/usage.md) — model modes, UI, CLI, options, and development
- [HTTP API](docs/api.md) — endpoints and request/response examples
- [Model and license notes](docs/model-and-license.md) — pinned downloads and third-party licensing

## License

The code in this repository is released under the [MIT License](LICENSE). Qwen model files are downloaded separately and are subject to their own [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE). This project is not affiliated with Qwen or Alibaba Cloud.
