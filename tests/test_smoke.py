"""Model-free smoke tests for the UI, HTTP API, and download helpers."""

import hashlib
import json
import re
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from qwen_explorer.download import sha256_of
from qwen_explorer.paths import MODEL_ROOT, model_dir_for
from qwen_explorer.profiles import MODEL_PROFILES, format_prompt
from qwen_explorer.server import make_handler
from qwen_explorer.ui import LOGIT_LENS_HTML


class FakeTokenizer:
    """Minimal tokenizer interface used by the HTTP handler."""

    def encode(self, prompt, add_special_tokens=True):
        return SimpleNamespace(ids=[1, 2])


class FakeModel:
    """Minimal model interface used to test request routing without loading weights."""

    tokenizer = FakeTokenizer()
    mode = "base"
    profile = SimpleNamespace(label="Base")

    def logit_lens(self, prompt, top_k=5, assistant_prefix=""):
        return [
            {
                "layer": "embeddings",
                "top_tokens": [
                    {"token_id": 9, "token": " hello", "probability": 0.8}
                ],
            },
            {
                "layer": "layer 1",
                "top_tokens": [
                    {"token_id": 9, "token": " hello", "probability": 0.7}
                ],
            },
        ]

    def generate(self, prompt, **kwargs):
        return (
            " hello",
            2,
            1,
            {
                "time_to_first_token_ms": 1.0,
                "prompt_processing_ms": 0.8,
                "prompt_tokens_per_second": 2.5,
                "tokens_per_second": 10.0,
                "decode_ms": 100.0,
                "total_ms": 101.0,
            },
            [{"token_id": 9, "text": " hello"}],
        )


class InstructFakeModel(FakeModel):
    """Fake Instruct model used for mode-specific UI and API checks."""

    mode = "instruct"
    profile = MODEL_PROFILES["instruct"]


class DownloadHelperTests(unittest.TestCase):
    def test_sha256_of(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_of(path), hashlib.sha256(b"abc").hexdigest())

    def test_manifests_are_pinned(self):
        self.assertEqual(set(MODEL_PROFILES), {"base", "instruct"})
        for profile in MODEL_PROFILES.values():
            self.assertEqual(len(profile.revision), 40)
            self.assertEqual(
                set(profile.files),
                {"config.json", "tokenizer.json", "model.safetensors"},
            )
            for checksum in profile.files.values():
                self.assertEqual(len(checksum), 64)
        self.assertEqual(MODEL_ROOT.name, "qwen")
        self.assertEqual(model_dir_for("base"), MODEL_ROOT / "base")
        self.assertEqual(model_dir_for("instruct"), MODEL_ROOT / "instruct")


class PromptFormattingTests(unittest.TestCase):
    def test_base_prompt_is_unchanged(self):
        self.assertEqual(format_prompt("Hello", "base"), "Hello")

    def test_instruct_prompt_uses_qwen_chat_template(self):
        formatted = format_prompt("Hello", "instruct")
        self.assertTrue(formatted.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\nHello<|im_end|>\n", formatted)
        self.assertTrue(formatted.endswith("<|im_start|>assistant\n"))

    def test_instruct_assistant_prefix_goes_inside_assistant_turn(self):
        formatted = format_prompt("Hello", "instruct", assistant_prefix="The")
        self.assertTrue(formatted.endswith("<|im_start|>assistant\nThe"))

    def test_base_rejects_assistant_prefix(self):
        with self.assertRaises(ValueError):
            format_prompt("Hello", "base", assistant_prefix="The")


class ServerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeModel(), 4096))
        cls.thread = Thread(target=cls.server.serve_forever)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def post_json(self, path, payload):
        request = Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            return response.status, json.load(response)

    def test_ui_page_has_both_tabs(self):
        with urlopen(self.base_url + "/") as response:
            page = response.read().decode("utf-8")
        self.assertEqual(response.status, 200)
        self.assertIn('id="lens-panel"', page)
        self.assertIn('id="generate-panel"', page)
        self.assertIn('id="layer-range"', page)
        self.assertIn('id="final-prediction"', page)
        self.assertIn("Base · Local · NumPy", page)
        self.assertIn('data-mode="base"', page)
        self.assertIn('id="lens-prefix"', page)
        self.assertIn('id="generate-prefix"', page)
        self.assertIn("Qwen Model Explorer", LOGIT_LENS_HTML)
        select = re.search(r'<select id="next-k">(.*?)</select>', LOGIT_LENS_HTML, re.S).group(1)
        self.assertEqual(re.findall(r"<option[^>]*>(\d+)</option>", select), ["5", "10", "15", "20"])

    def test_health(self):
        with urlopen(self.base_url + "/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})

    def test_generate_returns_tokens_and_metrics(self):
        status, payload = self.post_json(
            "/generate", {"prompt": "test", "max_new_tokens": 1, "temperature": 0}
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["text"], " hello")
        self.assertEqual(payload["tokens"], [{"token_id": 9, "text": " hello"}])
        self.assertIn("tokens_per_second", payload["metrics"])

    def test_logit_lens_returns_layers(self):
        status, payload = self.post_json("/logit-lens", {"prompt": "test", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["layers"]), 2)
        self.assertEqual(payload["layers"][-1]["top_tokens"][0]["token_id"], 9)

    def test_base_rejects_assistant_prefix(self):
        request = Request(
            self.base_url + "/logit-lens",
            data=json.dumps(
                {"prompt": "test", "assistant_prefix": "The"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 400)
        self.assertIn("assistant_prefix", json.loads(context.exception.read())["error"])

    def test_instruct_page_and_prefix_requests(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(InstructFakeModel(), 4096))
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/") as response:
                page = response.read().decode("utf-8")
            self.assertIn('data-mode="instruct"', page)
            self.assertIn("Instruct · Local · NumPy", page)

            request = Request(
                base + "/logit-lens",
                data=json.dumps(
                    {"prompt": "test", "top_k": 3, "assistant_prefix": "The"}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request) as response:
                payload = json.load(response)
            self.assertEqual(payload["assistant_prefix"], "The")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_logit_lens_rejects_invalid_top_k(self):
        request = Request(
            self.base_url + "/logit-lens",
            data=json.dumps({"prompt": "test", "top_k": 11}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 400)
        self.assertIn("top_k", json.loads(context.exception.read())["error"])


if __name__ == "__main__":
    unittest.main()
