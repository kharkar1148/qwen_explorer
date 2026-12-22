"""Local HTTP server, API endpoints, and command-line entry point.

Start the server with:
    poetry run qwen-explorer

The browser UI is served at http://127.0.0.1:8000/ by default.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .model import Qwen2Numpy
from .paths import model_dir_for
from .profiles import MODEL_PROFILES, format_prompt
from .ui import LOGIT_LENS_HTML


def make_handler(model, max_input_tokens):
    """Create a local HTTP handler. Requests share the model and run one at a time."""
    generation_lock = threading.Lock()
    mode = getattr(model, "mode", "base")
    profile = getattr(model, "profile", None)
    mode_label = profile.label if profile is not None else "Base"
    ui_page = (
        LOGIT_LENS_HTML
        .replace("Local · NumPy", f"{mode_label} · Local · NumPy")
        .replace("__MODEL_MODE__", mode)
    )

    class RequestHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            """Silence the base server's per-request log lines."""
            return

        def send_json(self, status, payload):
            """Send a Python dictionary to the client as a JSON response."""
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_html(self, status, page):
            """Send the built-in browser interface as an HTML response."""
            body = page.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_assistant_prefix(self, request):
            """Validate the optional Instruct-only assistant prefix field."""
            assistant_prefix = request.get("assistant_prefix", "")
            if not isinstance(assistant_prefix, str):
                raise ValueError('"assistant_prefix" must be a string.')
            if assistant_prefix and mode != "instruct":
                raise ValueError(
                    '"assistant_prefix" is only supported when the server runs with --mode instruct.'
                )
            return assistant_prefix

        def do_GET(self):
            """Serve the interactive page or answer a health check."""
            path = urlparse(self.path).path
            if path == "/":
                self.send_html(200, ui_page)
            elif path == "/health":
                self.send_json(200, {"status": "ok"})
            else:
                self.send_json(404, {"error": "Try GET /, GET /health, or POST /generate."})

        def do_POST(self):
            """Handle text generation or a Logit Lens diagnostic request."""
            path = urlparse(self.path).path
            if path == "/logit-lens":
                self.handle_logit_lens()
                return
            if path != "/generate":
                self.send_json(404, {"error": "Try POST /generate."})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("Request body must be between 1 byte and 1 MB.")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("The JSON body must be an object.")

                prompt = request.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError('Provide a non-empty string field named "prompt".')
                max_new_tokens = request.get("max_new_tokens", 128)
                if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
                    raise ValueError('"max_new_tokens" must be an integer.')
                if not 1 <= max_new_tokens <= 2048:
                    raise ValueError('"max_new_tokens" must be from 1 to 2048.')
                temperature = request.get("temperature", 0.7)
                if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
                    raise ValueError('"temperature" must be a number.')
                if not 0 <= temperature <= 2:
                    raise ValueError('"temperature" must be from 0 to 2; use 0 for greedy output.')
                top_p = request.get("top_p", 0.9)
                if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
                    raise ValueError('"top_p" must be a number.')
                if not 0 < top_p <= 1:
                    raise ValueError('"top_p" must be greater than 0 and at most 1.')
                assistant_prefix = self.read_assistant_prefix(request)

                # Check the prompt length in tokens, not characters, before inference.
                # Instruct mode includes chat-template and prefix tokens in this count.
                token_count = len(
                    model.tokenizer.encode(
                        format_prompt(prompt, mode, assistant_prefix),
                        add_special_tokens=True,
                    ).ids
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
                        temperature=float(temperature),
                        top_p=float(top_p),
                        assistant_prefix=assistant_prefix,
                    )
                print(
                    f"Request complete: {prompt_tokens} prompt tokens, "
                    f"{generated_tokens} generated tokens, "
                    f"{metrics['tokens_per_second']:.2f} generated tokens/s.",
                    flush=True,
                )
                self.send_json(200, {
                    "text": text,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "assistant_prefix": assistant_prefix,
                    "metrics": metrics,
                    "tokens": token_details,
                })
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
                self.send_json(400, {"error": str(error)})
            except Exception as error:
                print(f"Generation request failed: {error}", flush=True)
                self.send_json(500, {"error": "Model generation failed; check the server terminal."})

        def handle_logit_lens(self):
            """Validate a Logit Lens request and return layer-wise token guesses."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("Request body must be between 1 byte and 1 MB.")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("The JSON body must be an object.")

                prompt = request.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError('Provide a non-empty string field named "prompt".')
                top_k = request.get("top_k", 5)
                if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
                    raise ValueError('"top_k" must be an integer from 1 to 10.')
                assistant_prefix = self.read_assistant_prefix(request)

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
                self.send_json(200, {
                    "prompt_tokens": prompt_tokens,
                    "assistant_prefix": assistant_prefix,
                    "elapsed_ms": elapsed_ms,
                    "layers": results,
                })
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
                self.send_json(400, {"error": str(error)})
            except Exception as error:
                print(f"Logit Lens request failed: {error}", flush=True)
                self.send_json(500, {"error": "Logit Lens failed; check the server terminal."})

    return RequestHandler


def main():
    """Parse command-line options, load Qwen, and start the local HTTP server."""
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
        "--trace-shapes",
        action="store_true",
        help="Print matrix/vector dimensions for operations in the first prompt pass.",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    if args.max_input_tokens < 1:
        parser.error("--max-input-tokens must be positive")

    model_dir = args.model_dir if args.model_dir is not None else model_dir_for(args.mode)
    model = Qwen2Numpy(model_dir, mode=args.mode, trace_shapes=args.trace_shapes)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(model, args.max_input_tokens))
    print(f"Listening at http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.", flush=True)
    finally:
        server.server_close()
