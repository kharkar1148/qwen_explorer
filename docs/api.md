# HTTP API

The server binds to `127.0.0.1:8000` by default. There is no authentication or rate limiting; keep it on localhost unless you add protection.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Browser UI |
| `GET` | `/health` | Health check (`{"status":"ok"}`) |
| `POST` | `/generate` | Generate a continuation |
| `POST` | `/logit-lens` | Return layer-wise next-token guesses |
| `POST` | `/chat` | Multi-turn Instruct chat; NDJSON stream by default |
| `POST` | `/chat/reset` | Clear the cached chat prefix |
| `GET` | `/architecture` | Model dimensions and operation graph |

## Generate

```bash
curl http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The sun rises in the","max_new_tokens":50}'
```

Request fields:

- `prompt` (required): non-empty string.
- `max_new_tokens` (optional, default `128`): integer from 1 to 2048.
- `temperature` (optional, default `0.7`): 0 to 2; use `0` for greedy selection.
- `top_p` (optional, default `0.9`): greater than 0 and at most 1.
- `assistant_prefix` (optional, Instruct only): text inside the assistant turn before generation, e.g. `"The"`.
- `system_prompt` (optional, Instruct only): a string that replaces the default Qwen system prompt. Omit it or send a blank string to use the default.
- `layers` (optional): list of 1-based transformer layer numbers to run, e.g. `[1, 2, 5, 24]`. Omitted layers are skipped; defaults to all layers.

In Instruct mode, the server formats the prompt with the Qwen chat template. The result includes `text`, `prompt_tokens`, `generated_tokens`, `metrics`, and `tokens` (token IDs and decoded text). Metrics include time to first token, prompt processing time and throughput, decode time and throughput, and total time. Generation is returned after completion rather than streamed.

## Logit Lens

```bash
curl http://127.0.0.1:8000/logit-lens \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The sun rises in the","top_k":5}'
```

`top_k` is an integer from 1 to 10. In Instruct mode, `assistant_prefix` may also be supplied. The response includes prompt token count, elapsed time, and top token guesses for the embedding output and each transformer layer.

## Chat

`/chat` is available only in Instruct mode. Requests contain `messages`, an alternating list of user/assistant turns beginning and ending with a user message:

```bash
curl -N http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_new_tokens":64,"temperature":0}'
```

Other fields:

- `summary` (optional): compacted earlier context returned by the previous response.
- `system_prompt` (optional): a string that replaces the default Qwen system prompt for the reply. Omit it or send a blank string to use the default. Include it on each follow-up to keep using the same instructions.
- `max_new_tokens` (optional, default `256`): integer from 1 to 2048.
- `temperature` (optional, default `0.7`): 0 to 2.
- `top_p` (optional, default `0.9`): greater than 0 and at most 1.
- `stream` (optional, default `true`): when false, returns a single JSON object instead of NDJSON events.

Streaming sends a `start` event, zero or more token events, then a `done` event. If older turns must be compacted to fit the context budget, a `compact` event is sent with the new summary, summary token count, and number of compacted messages. The `start` event includes prompt/context budgets and cached-prefix counts; `done` includes the generated text, retained messages, summary, context usage, and timing metrics. For follow-up turns, send the returned `summary`, the retained `kept_messages`, the assistant reply, and the next user message. The server may reuse a matching cached conversation prefix. If even the latest user message and requested reply cannot fit, the request returns an error.

To request a non-streaming response or clear the cached prefix:

```bash
curl http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"max_new_tokens":32,"stream":false}'

curl -X POST http://127.0.0.1:8000/chat/reset
```

## Architecture

```bash
curl 'http://127.0.0.1:8000/architecture?tokens=8'
```

`tokens` is optional (default `8`), from 1 to the model's context limit. The response describes model dimensions, sequence length, embedding/layer/output stages, operations and tensor shapes, and per-layer parameter counts and weight statistics.
