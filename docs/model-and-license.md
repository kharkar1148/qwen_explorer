# Model files and licensing

The repository does not include model weights. `qwen-download-model` downloads three runtime files per mode from pinned Hugging Face revisions and verifies each file with SHA-256. Files are stored under `qwen/base/` and `qwen/instruct/`; this directory is ignored by Git and excluded from the Docker build context.

| Mode | Upstream model | Pinned revision |
| --- | --- | --- |
| `base` | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `instruct` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` |

The downloaded files are `config.json`, `tokenizer.json`, and `model.safetensors` (about 949 MB of weights per mode). Use `poetry run qwen-download-model --help` for download options; for example, `--mode instruct` downloads only Instruct and `--check-only` verifies existing files without network access.

The project code is MIT-licensed; Qwen model files are separate third-party materials licensed under Apache 2.0. Review the [Base model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) and [Instruct model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) for their applicable terms. This repository downloads the files at runtime rather than redistributing them. If you redistribute the model files, include the required license and upstream notices. “Qwen” is used to identify the compatible upstream models; this is not an official Qwen/Alibaba Cloud project.
