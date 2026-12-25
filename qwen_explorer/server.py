"""Flask server, API endpoints, and command-line entry point.

Start the server with:
    poetry run qwen-explorer

The browser UI is served at http://127.0.0.1:8000/ by default.
"""

import argparse
import json
import logging
import queue
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from .architecture import architecture_info, architecture_weight_stats
from .model import Qwen2Numpy
from .paths import model_dir_for
from .profiles import MODEL_PROFILES, format_chat, format_prompt, validate_chat_messages


DEFAULT_CHAT_CONTEXT_TOKENS = 8192


def create_app(model, max_input_tokens, chat_context_tokens=DEFAULT_CHAT_CONTEXT_TOKENS):
    """Create the Flask app serving the browser UI and inference APIs."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 1_000_000
    generation_lock = threading.Lock()
    architecture_stats_lock = threading.Lock()
    architecture_stats = None
    mode = getattr(model, "mode", "base")
    profile = getattr(model, "profile", None)
    mode_label = profile.label if profile is not None else "Base"

    def json_error(message, status=400):
        """Return a consistent JSON error response."""
        return jsonify({"error": message}), status

    def json_body():
        """Read a JSON object request body with an explicit JSON content type."""
        if not request.is_json:
            raise ValueError('Content-Type must be "application/json".')
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("The JSON body must be an object.")
        return payload

    def read_assistant_prefix(payload):
        """Validate the optional Instruct-only assistant prefix field."""
        assistant_prefix = payload.get("assistant_prefix", "")
        if not isinstance(assistant_prefix, str):
            raise ValueError('"assistant_prefix" must be a string.')
        if assistant_prefix and mode != "instruct":
            raise ValueError(
                '"assistant_prefix" is only supported when the server runs with --mode instruct.'
            )
        return assistant_prefix

    def read_system_prompt(payload):
        """Read the optional system prompt shared by Instruct generation and chat."""
        system_prompt = payload.get("system_prompt", "")
        if not isinstance(system_prompt, str):
            raise ValueError('"system_prompt" must be a string.')
        return system_prompt

    def read_prompt(payload):
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Provide a non-empty string field named "prompt".')
        return prompt

    def count_prompt_tokens(formatted):
        return len(model.tokenizer.encode(formatted, add_special_tokens=True).ids)

    def read_layer_selection(payload):
        """Validate the optional list of 1-based transformer layers to run."""
        if "layers" not in payload:
            return None
        layers = payload.get("layers")
        num_layers = int(getattr(model, "num_layers", 24))
        if not isinstance(layers, list):
            raise ValueError('"layers" must be a list of layer numbers.')
        if not layers:
            raise ValueError('"layers" must contain at least one layer.')
        normalized = []
        for layer in layers:
            if isinstance(layer, bool) or not isinstance(layer, int):
                raise ValueError('"layers" must contain integer layer numbers.')
            if not 1 <= layer <= num_layers:
                raise ValueError(
                    f'"layers" must contain numbers from 1 to {num_layers}.'
                )
            normalized.append(layer)
        return sorted(set(normalized))

    def read_sampling_options(payload, default_max_new_tokens):
        """Validate max_new_tokens, temperature, and top_p shared by generation routes."""
        max_new_tokens = payload.get("max_new_tokens", default_max_new_tokens)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError('"max_new_tokens" must be an integer.')
        if not 1 <= max_new_tokens <= 2048:
            raise ValueError('"max_new_tokens" must be from 1 to 2048.')
        temperature = payload.get("temperature", 0.7)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError('"temperature" must be a number.')
        if not 0 <= temperature <= 2:
            raise ValueError('"temperature" must be from 0 to 2; use 0 for greedy output.')
        top_p = payload.get("top_p", 0.9)
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise ValueError('"top_p" must be a number.')
        if not 0 < top_p <= 1:
            raise ValueError('"top_p" must be greater than 0 and at most 1.')
        return max_new_tokens, float(temperature), float(top_p)

    @app.get("/")
    def index():
        """Serve the interactive browser UI."""
        return render_template(
            "index.html",
            mode=mode,
            mode_label=mode_label,
            chat_context_tokens=chat_context_tokens,
            default_system_prompt=MODEL_PROFILES[mode].system_prompt,
            num_layers=int(getattr(model, "num_layers", 24)),
        )

    @app.get("/health")
    def health():
        """Return a small health check."""
        return jsonify({"status": "ok"})

    def get_architecture_stats():
        """Lazily compute and cache real per-layer weight statistics once."""
        nonlocal architecture_stats
        if architecture_stats is None:
            with architecture_stats_lock:
                if architecture_stats is None:
                    weights = getattr(model, "weights", None)
                    if isinstance(weights, dict) and weights:
                        started = time.perf_counter()
                        architecture_stats = architecture_weight_stats(weights)
                        elapsed = (time.perf_counter() - started) * 1000
                        print(
                            f"Architecture: computed layer weight statistics in {elapsed:.1f} ms.",
                            flush=True,
                        )
                    else:
                        architecture_stats = {}
        return architecture_stats

    @app.get("/architecture")
    def architecture():
        """Return model dimensions and the layer-by-layer operation graph."""
        try:
            raw_tokens = request.args.get("tokens", "8")
            try:
                tokens = int(raw_tokens)
            except (TypeError, ValueError):
                raise ValueError('"tokens" must be an integer.')
            stats = get_architecture_stats()
            return jsonify(
                architecture_info(getattr(model, "config", None), tokens, stats)
            )
        except ValueError as error:
            return json_error(str(error))

    @app.post("/prompt-budget")
    def prompt_budget():
        """Check the browser's minimum prompt without starting inference."""
        try:
            payload = json_body()
            prompt = read_prompt(payload)
            system_prompt = read_system_prompt(payload)
            target = payload.get("target")
            if target == "chat":
                max_new_tokens, _, _ = read_sampling_options(payload, 256)
                formatted = format_chat(
                    [{"role": "user", "content": prompt}], mode, system_prompt=system_prompt,
                )
                prompt_limit = min(
                    chat_context_tokens, getattr(model, "context_limit", chat_context_tokens),
                ) - max_new_tokens
                guidance = "Shorten the message or system prompt, or lower max reply tokens."
            elif target == "generate":
                max_new_tokens, _, _ = read_sampling_options(payload, 128)
                formatted = format_prompt(
                    prompt, mode, read_assistant_prefix(payload), system_prompt=system_prompt,
                )
                context_limit = getattr(model, "context_limit", max_input_tokens + max_new_tokens)
                prompt_limit = min(max_input_tokens, context_limit - max_new_tokens)
                guidance = "Shorten the prompt, system prompt, or assistant prefix."
            else:
                raise ValueError('"target" must be "chat" or "generate".')

            prompt_tokens = count_prompt_tokens(formatted)
            if prompt_tokens > prompt_limit:
                raise ValueError(
                    f"The prompt uses {prompt_tokens:,} tokens, but only "
                    f"{max(0, prompt_limit):,} are available. {guidance}"
                )
            return jsonify({"prompt_tokens": prompt_tokens, "prompt_limit": prompt_limit})
        except ValueError as error:
            return json_error(str(error))

    @app.post("/generate")
    def generate():
        """Generate a continuation for a plain prompt or Instruct user message."""
        try:
            payload = json_body()
            prompt = read_prompt(payload)
            max_new_tokens, temperature, top_p = read_sampling_options(payload, 128)
            assistant_prefix = read_assistant_prefix(payload)
            system_prompt = read_system_prompt(payload)
            layers = read_layer_selection(payload)

            # Check prompt length in tokens before inference. Instruct mode also
            # counts chat-template and assistant-prefix tokens.
            token_count = count_prompt_tokens(
                format_prompt(prompt, mode, assistant_prefix, system_prompt=system_prompt),
            )
            if token_count > max_input_tokens:
                raise ValueError(
                    f"Prompt is {token_count} tokens; limit is {max_input_tokens}. "
                    "Use a shorter prompt."
                )

            with generation_lock:
                text, prompt_tokens, generated_tokens, metrics, token_details = model.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    assistant_prefix=assistant_prefix,
                    layers=layers,
                    system_prompt=system_prompt,
                )
            print(
                f"Request complete: {prompt_tokens} prompt tokens, "
                f"{generated_tokens} generated tokens, "
                f"{metrics['tokens_per_second']:.2f} generated tokens/s.",
                flush=True,
            )
            num_layers = int(getattr(model, "num_layers", 24))
            return jsonify({
                "text": text,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,
                "assistant_prefix": assistant_prefix,
                "layers": layers if layers is not None else list(range(1, num_layers + 1)),
                "metrics": metrics,
                "tokens": token_details,
            })
        except ValueError as error:
            return json_error(str(error))
        except Exception as error:
            print(f"Generation request failed: {error}", flush=True)
            return json_error("Model generation failed; check the server terminal.", 500)

    @app.post("/logit-lens")
    def logit_lens():
        """Validate a Logit Lens request and return layer-wise token guesses."""
        try:
            payload = json_body()
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError('Provide a non-empty string field named "prompt".')
            top_k = payload.get("top_k", 5)
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
                raise ValueError('"top_k" must be an integer from 1 to 10.')
            assistant_prefix = read_assistant_prefix(payload)

            prompt_tokens = len(
                model.tokenizer.encode(
                    format_prompt(prompt, mode, assistant_prefix),
                    add_special_tokens=True,
                ).ids
            )
            if prompt_tokens > max_input_tokens:
                raise ValueError(
                    f"Prompt is {prompt_tokens} tokens; limit is {max_input_tokens}. "
                    "Use a shorter prompt."
                )

            print(
                f"Logit Lens request: {prompt_tokens} prompt tokens, top_k={top_k}.",
                flush=True,
            )
            started = time.perf_counter()
            with generation_lock:
                results = model.logit_lens(
                    prompt,
                    top_k=top_k,
                    assistant_prefix=assistant_prefix,
                )
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Logit Lens request complete in {elapsed_ms:.1f} ms.", flush=True)
            return jsonify({
                "prompt_tokens": prompt_tokens,
                "assistant_prefix": assistant_prefix,
                "elapsed_ms": elapsed_ms,
                "layers": results,
            })
        except ValueError as error:
            return json_error(str(error))
        except Exception as error:
            print(f"Logit Lens request failed: {error}", flush=True)
            return json_error("Logit Lens failed; check the server terminal.", 500)

    def stream_chat_response(messages, summary, max_new_tokens, temperature, top_p,
                             system_prompt):
        """Run chat generation in a worker thread and stream NDJSON events."""
        events = queue.Queue()

        def worker():
            with generation_lock:
                try:
                    def emit(payload):
                        events.put(payload)

                    result = model.chat_generate(
                        messages,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        max_context_tokens=chat_context_tokens,
                        summary=summary,
                        system_prompt=system_prompt,
                        on_token=lambda delta, _token_id: emit({"type": "token", "text": delta}),
                        on_compact=lambda info: emit({"type": "compact", **info}),
                        on_start=lambda info: emit({"type": "start", **info}),
                    )
                    events.put({
                        "type": "done",
                        "text": result["text"],
                        "prompt_tokens": result["prompt_tokens"],
                        "generated_tokens": result["generated_tokens"],
                        "kept_messages": result["kept_messages"],
                        "summary": result["summary"],
                        "summary_tokens": result["summary_tokens"],
                        "compacted_messages": result["compacted_messages"],
                        "metrics": result["metrics"],
                        "max_context_tokens": chat_context_tokens,
                        "context_tokens": (
                            result["prompt_tokens"] + result["generated_tokens"]
                        ),
                    })
                    print(
                        f"Chat stream complete: {result['prompt_tokens']} prompt tokens, "
                        f"{result['generated_tokens']} generated tokens, "
                        f"{result['metrics']['tokens_per_second']:.2f} generated tokens/s.",
                        flush=True,
                    )
                except ValueError as error:
                    events.put({"type": "error", "error": str(error)})
                except Exception as error:
                    print(f"Chat request failed: {error}", flush=True)
                    events.put({
                        "type": "error",
                        "error": "Chat generation failed; check the server terminal.",
                    })
                finally:
                    events.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        def stream():
            while True:
                event = events.get()
                if event is None:
                    break
                yield json.dumps(event, ensure_ascii=False) + "\n"

        return Response(
            stream(),
            mimetype="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/chat")
    def chat():
        """Validate a chat request and stream or return an Instruct reply."""
        try:
            if mode != "instruct":
                raise ValueError(
                    "Chat mode is only available when the server runs with --mode instruct."
                )
            payload = json_body()
            messages = validate_chat_messages(payload.get("messages"))
            summary = payload.get("summary", "")
            if not isinstance(summary, str):
                raise ValueError('"summary" must be a string.')
            system_prompt = read_system_prompt(payload)
            max_new_tokens, temperature, top_p = read_sampling_options(payload, 256)
            stream = payload.get("stream", True)
            if not isinstance(stream, bool):
                raise ValueError('"stream" must be a boolean.')

            print(
                f"Chat request: {len(messages)} messages, up to {max_new_tokens} new tokens"
                f"{', with compacted summary' if summary.strip() else ''}.",
                flush=True,
            )
            if not stream:
                with generation_lock:
                    result = model.chat_generate(
                        messages,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        max_context_tokens=chat_context_tokens,
                        summary=summary,
                        system_prompt=system_prompt,
                    )
                result["max_context_tokens"] = chat_context_tokens
                result["context_tokens"] = (
                    result["prompt_tokens"] + result["generated_tokens"]
                )
                print(
                    f"Chat request complete: {result['prompt_tokens']} prompt tokens, "
                    f"{result['generated_tokens']} generated tokens, "
                    f"{result['metrics']['tokens_per_second']:.2f} generated tokens/s.",
                    flush=True,
                )
                return jsonify(result)
            return stream_chat_response(
                messages,
                summary,
                max_new_tokens,
                temperature,
                top_p,
                system_prompt,
            )
        except ValueError as error:
            return json_error(str(error))
        except Exception as error:
            print(f"Chat request failed: {error}", flush=True)
            return json_error("Chat generation failed; check the server terminal.", 500)

    @app.post("/chat/reset")
    def chat_reset():
        """Forget the cached chat prefix after the browser clears the conversation."""
        try:
            if mode != "instruct":
                raise ValueError(
                    "Chat mode is only available when the server runs with --mode instruct."
                )
            with generation_lock:
                clear_cache = getattr(model, "clear_chat_cache", None)
                if callable(clear_cache):
                    clear_cache()
            return jsonify({"status": "ok"})
        except ValueError as error:
            return json_error(str(error))
        except Exception as error:
            print(f"Chat reset failed: {error}", flush=True)
            return json_error("Could not reset the chat cache.", 500)

    @app.after_request
    def add_privacy_headers(response):
        """Keep the browser UI self-contained and avoid leaking referrers."""
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
        )
        return response

    @app.errorhandler(404)
    def not_found(_error):
        return json_error(
            "Not found. Try GET /, GET /health, GET /architecture, POST /generate, "
            "POST /logit-lens, POST /chat, or POST /chat/reset.",
            404,
        )

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return json_error("Method not allowed for this endpoint.", 405)

    @app.errorhandler(413)
    def too_large(_error):
        return json_error("Request body must be at most 1 MB.", 413)

    return app


def main():
    """Parse command-line options, load Qwen, and start the local Flask server."""
    parser = argparse.ArgumentParser(description="Serve Qwen2 locally using NumPy.")
    parser.add_argument(
        "--mode",
        choices=tuple(MODEL_PROFILES),
        default="base",
        help="Model variant: base for text continuation, instruct for chat-formatted prompts (default: base).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Model folder (default: <project>/qwen/<mode>).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on. Defaults to this computer only.",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument(
        "--chat-context-tokens",
        type=int,
        default=DEFAULT_CHAT_CONTEXT_TOKENS,
        help=(
            "Token budget for an Instruct chat turn, including history and the reply "
            f"(default: {DEFAULT_CHAT_CONTEXT_TOKENS}). 8192 keeps decode near 10 tokens/s "
            "on an Apple M2; 16384 stays above 5 tokens/s. Larger values get slower."
        ),
    )
    parser.add_argument(
        "--trace-shapes",
        action="store_true",
        help="Print matrix/vector dimensions for operations in the first prompt pass.",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    if args.max_input_tokens < 1:
        parser.error("--max-input-tokens must be positive")
    if args.chat_context_tokens < 2:
        parser.error("--chat-context-tokens must be at least 2")

    model_dir = args.model_dir if args.model_dir is not None else model_dir_for(args.mode)
    model = Qwen2Numpy(model_dir, mode=args.mode, trace_shapes=args.trace_shapes)
    app = create_app(model, args.max_input_tokens, args.chat_context_tokens)
    print(f"Listening at http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        print("\nStopping server.", flush=True)
