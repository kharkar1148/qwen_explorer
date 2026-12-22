"""Model-free smoke tests for the UI, HTTP API, and download helpers."""

import hashlib
import json
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from qwen_explorer.download import MODEL_FILES, MODEL_REVISION, sha256_of
from qwen_explorer.paths import DEFAULT_MODEL_DIR
from qwen_explorer.server import make_handler
from qwen_explorer.ui import LOGIT_LENS_HTML


class FakeTokenizer:
    """Minimal tokenizer interface used by the HTTP handler."""

    def encode(self, prompt, add_special_tokens=True):
        return SimpleNamespace(ids=[1, 2])


class FakeModel:
    """Minimal model interface used to test request routing without loading weights."""

    tokenizer = FakeTokenizer()

    def logit_lens(self, prompt, top_k=5):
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


class DownloadHelperTests(unittest.TestCase):
    def test_sha256_of(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_of(path), hashlib.sha256(b"abc").hexdigest())

    def test_manifest_is_pinned(self):
        self.assertEqual(len(MODEL_REVISION), 40)
        self.assertEqual(
            set(MODEL_FILES), {"config.json", "tokenizer.json", "model.safetensors"}
        )
        for checksum in MODEL_FILES.values():
            self.assertEqual(len(checksum), 64)
        self.assertEqual(DEFAULT_MODEL_DIR.name, "qwen")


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
        self.assertIn("Qwen Model Explorer", LOGIT_LENS_HTML)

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
