"""Model-free smoke tests for the UI, HTTP API, and download helpers."""

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from qwen_explorer.architecture import architecture_info, architecture_weight_stats
import numpy as np

from qwen_explorer.download import sha256_of
from qwen_explorer.model import Qwen2Numpy
from qwen_explorer.paths import MODEL_ROOT, model_dir_for
from qwen_explorer.profiles import (
    MODEL_PROFILES,
    format_chat,
    format_prompt,
    trim_chat_messages,
)
from qwen_explorer.server import create_app

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "qwen_explorer"
TEMPLATE_PATH = PACKAGE_ROOT / "templates" / "index.html"
STYLES_PATH = PACKAGE_ROOT / "static" / "styles.css"
APP_JS_PATH = PACKAGE_ROOT / "static" / "app.js"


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

    def clear_chat_cache(self):
        return None

    def chat_generate(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9,
                      max_context_tokens=8192, summary="", on_token=None,
                      on_compact=None, on_start=None, *, system_prompt=""):
        if self.mode != "instruct":
            raise ValueError("Chat mode is only supported with --mode instruct.")
        self.last_chat_system_prompt = system_prompt
        compacted = 0
        kept = messages
        # Simulate compaction once the history has more than one complete turn.
        if len(messages) >= 3 and not summary:
            compacted = 2
            kept = messages[2:]
            summary = "Earlier turns summarized."
            if on_compact is not None:
                on_compact({
                    "summary": summary,
                    "summary_tokens": 4,
                    "compacted_messages": compacted,
                })
        if on_start is not None:
            on_start({
                "prompt_tokens": 12,
                "max_new_tokens": max_new_tokens,
                "max_context_tokens": max_context_tokens,
                "summary": summary,
                "summary_tokens": len(summary.split()),
                "compacted_messages": compacted,
                "cached_prompt_tokens": 0,
            })
        deltas = [" Hello", " from", " chat"]
        if on_token is not None:
            for delta in deltas:
                on_token(delta, 9)
        return {
            "text": "".join(deltas),
            "prompt_tokens": 12,
            "generated_tokens": 3,
            "kept_messages": kept,
            "summary": summary,
            "summary_tokens": len(summary.split()),
            "compacted_messages": compacted,
            "metrics": {
                "time_to_first_token_ms": 1.0,
                "prompt_processing_ms": 0.8,
                "prompt_tokens_per_second": 2.5,
                "cached_prompt_tokens": 0,
                "compaction_ms": 0.0,
                "tokens_per_second": 10.0,
                "decode_ms": 100.0,
                "total_ms": 101.0,
            },
            "tokens": [{"token_id": 9, "text": delta} for delta in deltas],
        }


class InstructFakeModel(FakeModel):
    """Fake Instruct model used for mode-specific UI and API checks."""

    mode = "instruct"
    profile = MODEL_PROFILES["instruct"]


class ArchitectureStatsTests(unittest.TestCase):
    def test_layers_expose_distinct_tensor_names_and_weight_stats(self):
        weights = {
            "model.layers.0.input_layernorm.weight": [1.0, 2.0],
            "model.layers.1.input_layernorm.weight": [2.0, 4.0],
            "model.embed_tokens.weight": [[1.0, 2.0], [3.0, 4.0]],
            "model.norm.weight": [1.0, 1.0],
        }
        stats = architecture_weight_stats(weights)
        info = architecture_info(tokens=3, stats=stats)
        self.assertEqual(len(info["layers"]), 24)
        layer_one = info["layers"][0]
        layer_two = info["layers"][1]
        self.assertEqual(layer_one["prefix"], "model.layers.0")
        self.assertEqual(layer_two["prefix"], "model.layers.1")
        self.assertEqual(
            layer_one["ops"]["attn_rmsnorm"]["weight_name"],
            "model.layers.0.input_layernorm.weight",
        )
        self.assertEqual(
            layer_two["ops"]["q_proj"]["weight_name"],
            "model.layers.1.self_attn.q_proj.weight",
        )
        self.assertAlmostEqual(layer_one["weight_rms"], (2.5) ** 0.5)
        self.assertAlmostEqual(layer_two["weight_rms"], (10.0) ** 0.5)
        self.assertNotEqual(layer_one["weight_rms"], layer_two["weight_rms"])
        self.assertIsNone(layer_one["ops"]["q_proj"]["weight_rms"])
        self.assertIn("weight_rms", info["global_ops"]["token_embedding"])
        self.assertIsNotNone(info["global_ops"]["token_embedding"]["weight_rms"])
        self.assertIsNotNone(info["global_ops"]["lm_head"]["weight_rms"])
        self.assertIsNotNone(info["global_ops"]["lm_head"]["weight_name"])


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
    def test_chat_system_prompt_override_and_blank_default(self):
        messages = [{"role": "user", "content": "Hi"}]
        formatted = format_chat(
            messages, "instruct", summary="Prior context.", system_prompt="  Reply in JSON.  ",
        )
        self.assertTrue(formatted.startswith(
            "<|im_start|>system\nReply in JSON.\n\n"
            "Summary of earlier conversation:\nPrior context.<|im_end|>\n"
        ))
        self.assertEqual(
            format_chat(messages, "instruct", system_prompt=" \n "),
            format_chat(messages, "instruct"),
        )

    def test_base_prompt_is_unchanged(self):
        self.assertEqual(format_prompt("Hello", "base"), "Hello")

    def test_instruct_prompt_uses_qwen_chat_template(self):
        formatted = format_prompt("Hello", "instruct")
        self.assertTrue(formatted.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\nHello<|im_end|>\n", formatted)
        self.assertTrue(formatted.endswith("<|im_start|>assistant\n"))

    def test_instruct_assistant_prefix_goes_inside_assistant_turn(self):
        formatted = format_prompt(
            "Hello", "instruct", assistant_prefix="The", system_prompt="Reply in JSON.",
        )
        self.assertTrue(formatted.startswith(
            "<|im_start|>system\nReply in JSON.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n"
        ))
        self.assertTrue(formatted.endswith("<|im_start|>assistant\nThe"))

    def test_base_rejects_assistant_prefix(self):
        with self.assertRaises(ValueError):
            format_prompt("Hello", "base", assistant_prefix="The")

    def test_instruct_chat_formats_all_turns(self):
        formatted = format_chat(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How are you?"},
            ],
            "instruct",
        )
        self.assertTrue(formatted.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\nHi<|im_end|>\n", formatted)
        self.assertIn("<|im_start|>assistant\nHello!<|im_end|>\n", formatted)
        self.assertIn(
            "<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n",
            formatted,
        )
        self.assertEqual(formatted.count("<|im_start|>"), 5)

    def test_instruct_chat_summary_is_placed_in_system_message(self):
        formatted = format_chat(
            [{"role": "user", "content": "And what did I say my name was?"}],
            "instruct",
            summary="The user said their name is Ada.",
        )
        self.assertIn(
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
            "You are a helpful assistant.\n\nSummary of earlier conversation:\n"
            "The user said their name is Ada.<|im_end|>\n",
            formatted,
        )
        with self.assertRaises(ValueError):
            format_chat([{"role": "user", "content": "Hi"}], "instruct", summary=123)

    def test_chat_rejects_base_and_invalid_histories(self):
        messages = [{"role": "user", "content": "Hi"}]
        with self.assertRaises(ValueError):
            format_chat(messages, "base")
        with self.assertRaises(ValueError):
            format_chat([], "instruct")
        with self.assertRaises(ValueError):
            format_chat(
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                "instruct",
            )
        with self.assertRaises(ValueError):
            format_chat(
                [
                    {"role": "assistant", "content": "Hello"},
                    {"role": "user", "content": "Hi"},
                ],
                "instruct",
            )
        with self.assertRaises(ValueError):
            format_chat([{"role": "user", "content": "   "}], "instruct")

    def test_trim_chat_messages_drops_oldest_turns_and_keeps_latest(self):
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
        ]
        # Count tokens as characters; the template overhead is about 70 chars.
        kept, trimmed, tokens = trim_chat_messages(
            messages,
            "instruct",
            max_context_tokens=230,
            max_new_tokens=10,
            count_tokens=len,
            headroom=0,
        )
        self.assertEqual(trimmed, 2)
        self.assertEqual([item["content"] for item in kept], ["u2", "a2", "u3"])
        self.assertLessEqual(tokens + 10, 230)
        self.assertIn("u3", format_chat(kept, "instruct"))

        # Trimming frees extra headroom for future turns when requested.
        longer_history = [
            {"role": "user", "content": "x" * 120},
            {"role": "assistant", "content": "y" * 120},
            *messages,
        ]
        kept_headroom, trimmed_headroom, tokens_headroom = trim_chat_messages(
            longer_history,
            "instruct",
            max_context_tokens=400,
            max_new_tokens=10,
            count_tokens=len,
            headroom=100,
        )
        self.assertEqual(trimmed_headroom, 2)
        self.assertLessEqual(tokens_headroom + 10 + 100, 400)
        self.assertEqual([item["content"] for item in kept_headroom], ["u1", "a1", "u2", "a2", "u3"])

    def test_trim_chat_messages_rejects_oversized_latest_message(self):
        with self.assertRaises(ValueError):
            trim_chat_messages(
                [{"role": "user", "content": "x" * 300}],
                "instruct",
                max_context_tokens=100,
                max_new_tokens=10,
                count_tokens=len,
            )


class ServerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(FakeModel(), 4096)
        cls.client = cls.app.test_client()

    def post_json(self, path, payload):
        response = self.client.post(path, json=payload)
        return response.status_code, response.get_json()

    def test_ui_page_and_static_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("default-src 'self'", response.headers.get("Content-Security-Policy", ""))
        self.assertIn("script-src 'self'", response.headers.get("Content-Security-Policy", ""))
        page = response.get_data(as_text=True)
        self.assertIn('id="lens-panel"', page)
        self.assertIn('id="generate-panel"', page)
        self.assertIn('id="layer-range"', page)
        self.assertIn('id="final-prediction"', page)
        self.assertIn("Base · Local · NumPy", page)
        self.assertIn('data-mode="base"', page)
        self.assertIn('data-chat-context-tokens="8192"', page)
        self.assertIn('id="lens-prefix"', page)
        self.assertIn('id="generate-prefix"', page)
        self.assertIn('id="chat-panel"', page)
        self.assertIn('id="tab-chat"', page)
        self.assertIn('id="chat-messages"', page)
        self.assertIn('id="chat-input"', page)
        self.assertIn('id="chat-context-label"', page)
        self.assertIn('id="chat-context-fill"', page)
        self.assertIn('id="chat-summary-card"', page)
        self.assertIn('id="tab-arch"', page)
        self.assertIn('id="arch-panel"', page)
        self.assertIn('id="arch-tokens"', page)
        self.assertIn('id="arch-flow"', page)
        self.assertIn('id="arch-detail"', page)
        self.assertIn('id="arch-layer-grid"', page)
        self.assertIn('id="arch-layer-info"', page)
        self.assertNotIn("__CHAT_CONTEXT_TOKENS__", page)
        self.assertNotIn("__MODEL_MODE__", page)
        self.assertIn('/static/styles.css', page)
        self.assertIn('/static/app.js', page)
        template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn("Qwen Model Explorer", template_text)
        self.assertIn("{{ chat_context_tokens }}", template_text)
        self.assertNotIn("<script>", template_text)
        select = re.search(r'<select id="next-k">(.*?)</select>', template_text, re.S).group(1)
        self.assertEqual(re.findall(r"<option[^>]*>(\d+)</option>", select), ["5", "10", "15", "20"])

        css_response = self.client.get("/static/styles.css")
        self.assertEqual(css_response.status_code, 200)
        css_text_response = css_response.get_data(as_text=True)
        self.assertIn(".chat-messages", css_text_response)
        css_response.close()
        js_response = self.client.get("/static/app.js")
        self.assertEqual(js_response.status_code, 200)
        script = js_response.get_data(as_text=True)
        self.assertIn("document.body.dataset.chatContextTokens", script)
        self.assertNotIn("innerHTML", script)
        self.assertNotIn("eval(", script)
        js_response.close()
        self.assertTrue(STYLES_PATH.is_file())
        self.assertTrue(APP_JS_PATH.is_file())

        # The UI must stay self-contained: no Google Fonts, CDNs, analytics,
        # or any other third-party browser requests.
        css_text = STYLES_PATH.read_text(encoding="utf-8")
        for text in (template_text, css_text, script):
            self.assertNotIn("@import", text)
            self.assertNotIn("fonts.googleapis", text)
            self.assertNotIn("fonts.gstatic", text)
            self.assertNotIn("google-analytics", text)
            self.assertNotRegex(text, r'(?:src|href)\s*=\s*["\']https?://')
            self.assertNotRegex(text, r'url\(\s*["\']?https?://')
        self.assertNotIn("Inter,", css_text)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_generate_returns_tokens_and_metrics(self):
        status, payload = self.post_json(
            "/generate", {"prompt": "test", "max_new_tokens": 1, "temperature": 0}
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["text"], " hello")
        self.assertEqual(payload["tokens"], [{"token_id": 9, "text": " hello"}])
        self.assertIn("tokens_per_second", payload["metrics"])

    def test_api_rejects_json_sent_with_non_json_content_type(self):
        response = self.client.post(
            "/generate",
            data='{"prompt":"test","max_new_tokens":1}',
            content_type="text/plain",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("application/json", response.get_json()["error"])

    def test_architecture_endpoint_returns_stage_graph(self):
        response = self.client.get("/architecture?tokens=5")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["model_name"], "Qwen2.5-0.5B")
        self.assertEqual(data["dimensions"]["tokens"], 5)
        self.assertEqual(data["dimensions"]["hidden_size"], 896)
        self.assertEqual(data["dimensions"]["num_layers"], 24)
        stages = {stage["id"]: stage for stage in data["stages"]}
        self.assertEqual(list(stages), ["embedding", "layer", "output"])
        self.assertEqual(stages["layer"]["repeat"], 24)
        layer_ops = {item["id"]: item for item in stages["layer"]["ops"]}
        self.assertEqual(layer_ops["q_proj"]["output_shape"], [5, 14, 64])
        self.assertEqual(layer_ops["k_proj"]["output_shape"], [5, 2, 64])
        self.assertEqual(layer_ops["attention_scores"]["output_shape"], [2, 7, 5, 5])
        self.assertEqual(layer_ops["silu"]["output_shape"], [5, 4864])
        self.assertEqual(layer_ops["residual_mlp"]["output_shape"], [5, 896])
        self.assertEqual(stages["embedding"]["ops"][0]["output_shape"], [5, 896])
        self.assertEqual(stages["output"]["ops"][1]["output_shape"], [151936])
        self.assertEqual(len(data["layers"]), 24)
        self.assertEqual(data["layers"][0]["prefix"], "model.layers.0")
        self.assertEqual(
            data["layers"][0]["ops"]["q_proj"]["weight_name"],
            "model.layers.0.self_attn.q_proj.weight",
        )
        self.assertEqual(
            data["layers"][1]["ops"]["q_proj"]["weight_name"],
            "model.layers.1.self_attn.q_proj.weight",
        )
        self.assertEqual(data["layers"][0]["ops"]["q_proj"]["weight_shape"], [896, 896])
        self.assertIn("token_embedding", data["global_ops"])
        for stage in data["stages"]:
            for item in stage["ops"]:
                for key in (
                    "id", "name", "category", "short", "formula", "input_shape",
                    "output_shape", "summary", "detail", "tip",
                ):
                    self.assertIn(key, item)
        bad = self.client.get("/architecture?tokens=0")
        self.assertEqual(bad.status_code, 400)
        bad_text = self.client.get("/architecture?tokens=abc")
        self.assertEqual(bad_text.status_code, 400)

    def test_logit_lens_returns_layers(self):
        status, payload = self.post_json("/logit-lens", {"prompt": "test", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["layers"]), 2)
        self.assertEqual(payload["layers"][-1]["top_tokens"][0]["token_id"], 9)

    def test_base_rejects_assistant_prefix(self):
        with self.assertRaises(ValueError):
            format_prompt("Hello", "base", assistant_prefix="The")

    def test_instruct_chat_formats_all_turns(self):
        formatted = format_chat(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How are you?"},
            ],
            "instruct",
        )
        self.assertTrue(formatted.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\nHi<|im_end|>\n", formatted)
        self.assertIn("<|im_start|>assistant\nHello!<|im_end|>\n", formatted)
        self.assertIn(
            "<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n",
            formatted,
        )
        self.assertEqual(formatted.count("<|im_start|>"), 5)

    def test_instruct_chat_summary_is_placed_in_system_message(self):
        formatted = format_chat(
            [{"role": "user", "content": "And what did I say my name was?"}],
            "instruct",
            summary="The user said their name is Ada.",
        )
        self.assertIn(
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
            "You are a helpful assistant.\n\nSummary of earlier conversation:\n"
            "The user said their name is Ada.<|im_end|>\n",
            formatted,
        )
        with self.assertRaises(ValueError):
            format_chat([{"role": "user", "content": "Hi"}], "instruct", summary=123)

    def test_chat_rejects_base_and_invalid_histories(self):
        messages = [{"role": "user", "content": "Hi"}]
        with self.assertRaises(ValueError):
            format_chat(messages, "base")
        with self.assertRaises(ValueError):
            format_chat([], "instruct")
        with self.assertRaises(ValueError):
            format_chat(
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                "instruct",
            )
        with self.assertRaises(ValueError):
            format_chat(
                [
                    {"role": "assistant", "content": "Hello"},
                    {"role": "user", "content": "Hi"},
                ],
                "instruct",
            )
        with self.assertRaises(ValueError):
            format_chat([{"role": "user", "content": "   "}], "instruct")

    def test_trim_chat_messages_drops_oldest_turns_and_keeps_latest(self):
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
        ]
        # Count tokens as characters; the template overhead is about 70 chars.
        kept, trimmed, tokens = trim_chat_messages(
            messages,
            "instruct",
            max_context_tokens=230,
            max_new_tokens=10,
            count_tokens=len,
            headroom=0,
        )
        self.assertEqual(trimmed, 2)
        self.assertEqual([item["content"] for item in kept], ["u2", "a2", "u3"])
        self.assertLessEqual(tokens + 10, 230)
        self.assertIn("u3", format_chat(kept, "instruct"))

        # Trimming frees extra headroom for future turns when requested.
        longer_history = [
            {"role": "user", "content": "x" * 120},
            {"role": "assistant", "content": "y" * 120},
            *messages,
        ]
        kept_headroom, trimmed_headroom, tokens_headroom = trim_chat_messages(
            longer_history,
            "instruct",
            max_context_tokens=400,
            max_new_tokens=10,
            count_tokens=len,
            headroom=100,
        )
        self.assertEqual(trimmed_headroom, 2)
        self.assertLessEqual(tokens_headroom + 10 + 100, 400)
        self.assertEqual([item["content"] for item in kept_headroom], ["u1", "a1", "u2", "a2", "u3"])

    def test_trim_chat_messages_rejects_oversized_latest_message(self):
        with self.assertRaises(ValueError):
            trim_chat_messages(
                [{"role": "user", "content": "x" * 300}],
                "instruct",
                max_context_tokens=100,
                max_new_tokens=10,
                count_tokens=len,
            )


class LayerSelectionTests(unittest.TestCase):
    def make_model(self):
        model = Qwen2Numpy.__new__(Qwen2Numpy)
        model.num_layers = 3
        model.hidden_size = 4
        model.num_heads = 2
        model.num_kv_heads = 1
        model.head_dim = 2
        model.intermediate_size = 6
        model.rms_norm_eps = 1e-6
        model.rope_theta = 10000.0
        model.trace_shapes = False
        model._trace_this_forward = False
        model._shape_trace_done = True
        half = model.head_dim // 2
        model.rope_inv_freq = 1.0 / (
            model.rope_theta ** (np.arange(half, dtype=np.float32) / half)
        )
        rng = np.random.default_rng(7)
        weights = {
            "model.embed_tokens.weight": rng.normal(size=(7, 4)).astype(np.float32),
            "model.norm.weight": np.ones(4, dtype=np.float32),
        }
        for layer_index in range(model.num_layers):
            prefix = f"model.layers.{layer_index}."
            weights[prefix + "input_layernorm.weight"] = np.ones(4, dtype=np.float32)
            weights[prefix + "post_attention_layernorm.weight"] = np.ones(4, dtype=np.float32)
            weights[prefix + "self_attn.q_proj.weight"] = rng.normal(size=(4, 4)).astype(np.float32)
            weights[prefix + "self_attn.k_proj.weight"] = rng.normal(size=(2, 4)).astype(np.float32)
            weights[prefix + "self_attn.v_proj.weight"] = rng.normal(size=(2, 4)).astype(np.float32)
            weights[prefix + "self_attn.o_proj.weight"] = rng.normal(size=(4, 4)).astype(np.float32)
            weights[prefix + "mlp.gate_proj.weight"] = rng.normal(size=(6, 4)).astype(np.float32)
            weights[prefix + "mlp.up_proj.weight"] = rng.normal(size=(6, 4)).astype(np.float32)
            weights[prefix + "mlp.down_proj.weight"] = rng.normal(size=(4, 6)).astype(np.float32)
        model.weights = weights
        return model

    def test_skipped_layer_is_bypassed_unchanged(self):
        model = self.make_model()
        token_ids = [1, 2, 3]
        full_logits, _ = model.forward(token_ids)
        all_logits, _ = model.forward(token_ids, active_layers={0, 1, 2})
        self.assertTrue(np.allclose(full_logits, all_logits))

        subset_logits, _ = model.forward(token_ids, active_layers={0, 2})
        self.assertFalse(np.allclose(full_logits, subset_logits))

        # Zeroing layer 2's two residual writes should match skipping it.
        for name in (
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
        ):
            model.weights[name] = np.zeros_like(model.weights[name])
        zeroed_logits, _ = model.forward(token_ids)
        self.assertTrue(np.allclose(subset_logits, zeroed_logits))

    def test_cached_decode_with_skipped_first_layer_matches_full_pass(self):
        model = self.make_model()
        active = {1, 2}
        prompt_logits, cache = model.forward([1, 2, 3], active_layers=active)
        step_logits, _ = model.forward(
            [4], past_key_values=cache, active_layers=active
        )
        full_logits, _ = model.forward([1, 2, 3, 4], active_layers=active)
        self.assertTrue(np.allclose(step_logits, full_logits))

    def test_normalize_layers(self):
        model = self.make_model()
        self.assertIsNone(model._normalize_layers(None))
        self.assertEqual(model._normalize_layers([3, 1, 3]), [1, 3])
        for bad in ([], [0], [4], ["1"], [True]):
            with self.assertRaises(ValueError):
                model._normalize_layers(bad)

    def test_generate_with_layer_subset_runs_autoregressively(self):
        model = self.make_model()

        class TinyTokenizer:
            def encode(self, prompt, add_special_tokens=True):
                return SimpleNamespace(ids=[1, 2])

            def decode(self, ids, skip_special_tokens=True):
                return "x" * len(ids)

        model.tokenizer = TinyTokenizer()
        model.mode = "base"
        model.context_limit = 64
        model.eos_token_id = None
        text, prompt_tokens, generated_tokens, metrics, tokens = model.generate(
            "test", max_new_tokens=4, temperature=0, layers=[2, 3]
        )
        self.assertEqual(prompt_tokens, 2)
        self.assertEqual(generated_tokens, 4)
        self.assertEqual(len(tokens), 4)
        self.assertEqual(text, "xxxx")
        self.assertGreaterEqual(metrics["tokens_per_second"], 0.0)


class ServerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(FakeModel(), 4096)
        cls.client = cls.app.test_client()

    def post_json(self, path, payload):
        response = self.client.post(path, json=payload)
        return response.status_code, response.get_json()

    def test_ui_page_and_static_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("default-src 'self'", response.headers.get("Content-Security-Policy", ""))
        self.assertIn("script-src 'self'", response.headers.get("Content-Security-Policy", ""))
        page = response.get_data(as_text=True)
        self.assertIn('id="lens-panel"', page)
        self.assertIn('id="generate-panel"', page)
        self.assertIn('id="tab-layers"', page)
        self.assertIn('id="layers-panel"', page)
        self.assertIn('id="layers-layer-grid"', page)
        self.assertIn('id="layers-select-all"', page)
        self.assertIn('id="layers-select-none"', page)
        self.assertIn('id="layers-next-k"', page)
        self.assertIn('id="layers-results"', page)
        self.assertIn('data-num-layers="24"', page)
        self.assertIn('Custom layers', page)
        self.assertIn('id="layer-range"', page)
        self.assertIn('id="final-prediction"', page)
        self.assertIn("Base · Local · NumPy", page)
        self.assertIn('data-mode="base"', page)
        self.assertIn('data-chat-context-tokens="8192"', page)
        self.assertIn('id="lens-prefix"', page)
        self.assertIn('id="generate-prefix"', page)
        self.assertIn('id="chat-panel"', page)
        self.assertIn('id="tab-chat"', page)
        self.assertIn('id="chat-messages"', page)
        self.assertIn('id="chat-input"', page)
        self.assertIn('id="chat-context-label"', page)
        self.assertIn('id="chat-context-fill"', page)
        self.assertIn('id="chat-summary-card"', page)
        self.assertIn('id="tab-arch"', page)
        self.assertIn('id="arch-panel"', page)
        self.assertIn('id="arch-tokens"', page)
        self.assertIn('id="arch-flow"', page)
        self.assertIn('id="arch-detail"', page)
        self.assertIn('id="arch-layer-grid"', page)
        self.assertIn('id="arch-layer-info"', page)
        self.assertNotIn("__CHAT_CONTEXT_TOKENS__", page)
        self.assertNotIn("__MODEL_MODE__", page)
        self.assertIn('/static/styles.css', page)
        self.assertIn('/static/app.js', page)
        template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn("Qwen Model Explorer", template_text)
        self.assertIn("{{ chat_context_tokens }}", template_text)
        self.assertNotIn("<script>", template_text)
        select = re.search(r'<select id="next-k">(.*?)</select>', template_text, re.S).group(1)
        self.assertEqual(re.findall(r"<option[^>]*>(\d+)</option>", select), ["5", "10", "15", "20"])
        layers_select = re.search(
            r'<select id="layers-next-k">(.*?)</select>', template_text, re.S
        ).group(1)
        self.assertEqual(
            re.findall(r"<option[^>]*>(\d+)</option>", layers_select),
            ["20", "50", "100"],
        )

        css_response = self.client.get("/static/styles.css")
        self.assertEqual(css_response.status_code, 200)
        css_text_response = css_response.get_data(as_text=True)
        self.assertIn(".chat-messages", css_text_response)
        self.assertIn(".layer-toggle", css_text_response)
        css_response.close()
        js_response = self.client.get("/static/app.js")
        self.assertEqual(js_response.status_code, 200)
        script = js_response.get_data(as_text=True)
        self.assertIn("document.body.dataset.chatContextTokens", script)
        self.assertIn("buildLayerToggleGrid", script)
        self.assertNotIn("innerHTML", script)
        self.assertNotIn("eval(", script)
        js_response.close()
        self.assertTrue(STYLES_PATH.is_file())
        self.assertTrue(APP_JS_PATH.is_file())

        # The UI must stay self-contained: no Google Fonts, CDNs, analytics,
        # or any other third-party browser requests.
        css_text = STYLES_PATH.read_text(encoding="utf-8")
        for text in (template_text, css_text, script):
            self.assertNotIn("@import", text)
            self.assertNotIn("fonts.googleapis", text)
            self.assertNotIn("fonts.gstatic", text)
            self.assertNotIn("google-analytics", text)
            self.assertNotRegex(text, r'(?:src|href)\s*=\s*["\']https?://')
            self.assertNotRegex(text, r'url\(\s*["\']?https?://')
        self.assertNotIn("Inter,", css_text)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_generate_returns_tokens_and_metrics(self):
        status, payload = self.post_json(
            "/generate", {"prompt": "test", "max_new_tokens": 1, "temperature": 0}
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["text"], " hello")
        self.assertEqual(payload["tokens"], [{"token_id": 9, "text": " hello"}])
        self.assertIn("tokens_per_second", payload["metrics"])

    def test_generate_accepts_layer_subset_and_rejects_bad_layers(self):
        status, payload = self.post_json(
            "/generate", {"prompt": "test", "layers": [24, 2, 2], "max_new_tokens": 10}
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["layers"], [2, 24])
        for bad_layers in ([], [0], [25], ["1"], "all", [True], None):
            response = self.client.post(
                "/generate", json={"prompt": "test", "layers": bad_layers}
            )
            self.assertEqual(response.status_code, 400, bad_layers)
            self.assertIn("layers", response.get_json()["error"])

    def test_architecture_endpoint_returns_stage_graph(self):
        response = self.client.get("/architecture?tokens=5")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["model_name"], "Qwen2.5-0.5B")
        self.assertEqual(data["dimensions"]["tokens"], 5)
        self.assertEqual(data["dimensions"]["hidden_size"], 896)
        self.assertEqual(data["dimensions"]["num_layers"], 24)
        stages = {stage["id"]: stage for stage in data["stages"]}
        self.assertEqual(list(stages), ["embedding", "layer", "output"])
        self.assertEqual(stages["layer"]["repeat"], 24)
        layer_ops = {item["id"]: item for item in stages["layer"]["ops"]}
        self.assertEqual(layer_ops["q_proj"]["output_shape"], [5, 14, 64])
        self.assertEqual(layer_ops["k_proj"]["output_shape"], [5, 2, 64])
        self.assertEqual(layer_ops["attention_scores"]["output_shape"], [2, 7, 5, 5])
        self.assertEqual(layer_ops["silu"]["output_shape"], [5, 4864])
        self.assertEqual(layer_ops["residual_mlp"]["output_shape"], [5, 896])
        self.assertEqual(stages["embedding"]["ops"][0]["output_shape"], [5, 896])
        self.assertEqual(stages["output"]["ops"][1]["output_shape"], [151936])
        self.assertEqual(len(data["layers"]), 24)
        self.assertEqual(data["layers"][0]["prefix"], "model.layers.0")
        self.assertEqual(
            data["layers"][0]["ops"]["q_proj"]["weight_name"],
            "model.layers.0.self_attn.q_proj.weight",
        )
        self.assertEqual(
            data["layers"][1]["ops"]["q_proj"]["weight_name"],
            "model.layers.1.self_attn.q_proj.weight",
        )
        self.assertEqual(data["layers"][0]["ops"]["q_proj"]["weight_shape"], [896, 896])
        self.assertIn("token_embedding", data["global_ops"])
        for stage in data["stages"]:
            for item in stage["ops"]:
                for key in (
                    "id", "name", "category", "short", "formula", "input_shape",
                    "output_shape", "summary", "detail", "tip",
                ):
                    self.assertIn(key, item)
        bad = self.client.get("/architecture?tokens=0")
        self.assertEqual(bad.status_code, 400)
        bad_text = self.client.get("/architecture?tokens=abc")
        self.assertEqual(bad_text.status_code, 400)

    def test_logit_lens_returns_layers(self):
        status, payload = self.post_json("/logit-lens", {"prompt": "test", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["layers"]), 2)
        self.assertEqual(payload["layers"][-1]["top_tokens"][0]["token_id"], 9)

    def test_base_rejects_assistant_prefix(self):
        response = self.client.post(
            "/logit-lens", json={"prompt": "test", "assistant_prefix": "The"}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("assistant_prefix", response.get_json()["error"])

    def test_base_rejects_chat(self):
        response = self.client.post(
            "/chat", json={"messages": [{"role": "user", "content": "Hi"}]}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("instruct", response.get_json()["error"])

    def test_instruct_page_and_prefix_requests(self):
        client = create_app(InstructFakeModel(), 4096).test_client()
        page = client.get("/").get_data(as_text=True)
        self.assertIn('data-mode="instruct"', page)
        self.assertIn("Instruct · Local · NumPy", page)
        self.assertIn("8192", page)
        self.assertNotIn("__CHAT_CONTEXT_TOKENS__", page)

        response = client.post(
            "/logit-lens",
            json={"prompt": "test", "top_k": 3, "assistant_prefix": "The"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["assistant_prefix"], "The")

        # Non-streaming chat returns the full reply and kept history.
        response = client.post(
            "/chat",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
                "max_new_tokens": 3,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["text"], " Hello from chat")
        self.assertEqual(payload["generated_tokens"], 3)
        self.assertEqual(payload["kept_messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(payload["max_context_tokens"], 8192)
        self.assertEqual(payload["context_tokens"], 15)

        # Streaming chat emits NDJSON events from start through done.
        response = client.post(
            "/chat",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
                "max_new_tokens": 3,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/x-ndjson", response.content_type)
        lines = [
            json.loads(line)
            for line in response.get_data(as_text=True).splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [event["type"] for event in lines],
            ["start", "token", "token", "token", "done"],
        )
        self.assertEqual(lines[0]["prompt_tokens"], 12)
        self.assertEqual(lines[0]["max_context_tokens"], 8192)
        self.assertEqual("".join(event["text"] for event in lines[1:-1]), " Hello from chat")
        self.assertEqual(lines[-1]["text"], " Hello from chat")
        self.assertEqual(lines[-1]["metrics"]["cached_prompt_tokens"], 0)
        self.assertEqual(lines[-1]["summary"], "")
        self.assertEqual(lines[-1]["compacted_messages"], 0)

        # A longer history triggers compaction events and returns the summary.
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "How are you?"},
                ],
                "summary": "",
                "stream": True,
                "max_new_tokens": 3,
            },
        )
        self.assertEqual(response.status_code, 200)
        compact_lines = [
            json.loads(line)
            for line in response.get_data(as_text=True).splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [event["type"] for event in compact_lines],
            ["compact", "start", "token", "token", "token", "done"],
        )
        self.assertEqual(compact_lines[0]["compacted_messages"], 2)
        self.assertEqual(compact_lines[0]["summary"], "Earlier turns summarized.")
        self.assertEqual(compact_lines[1]["compacted_messages"], 2)
        done = compact_lines[-1]
        self.assertEqual(done["summary"], "Earlier turns summarized.")
        self.assertEqual(done["kept_messages"], [{"role": "user", "content": "How are you?"}])
        self.assertEqual(done["compacted_messages"], 2)
        self.assertEqual(done["summary_tokens"], 3)

        # Invalid chat history is rejected before streaming starts.
        bad = client.post(
            "/chat", json={"messages": [{"role": "assistant", "content": "Hi"}]}
        )
        self.assertEqual(bad.status_code, 400)

        reset_response = client.post("/chat/reset")
        self.assertEqual(reset_response.status_code, 200)
        self.assertEqual(reset_response.get_json(), {"status": "ok"})

    def test_prompt_budget_counts_formatted_inputs_before_inference(self):
        class CountingTokenizer:
            def encode(self, text, add_special_tokens=True):
                return SimpleNamespace(ids=range(len(text)))

        model = InstructFakeModel()
        model.tokenizer = CountingTokenizer()
        prompt = "Hi"
        system_prompt = "Reply in JSON."
        prefix = "Start here."
        chat_tokens = len(format_chat(
            [{"role": "user", "content": prompt}], "instruct", system_prompt=system_prompt,
        ))
        generate_tokens = len(format_prompt(
            prompt, "instruct", prefix, system_prompt=system_prompt,
        ))
        model.context_limit = generate_tokens + 64
        client = create_app(model, generate_tokens + 10, chat_tokens + 64).test_client()

        for target, expected_tokens, fields in (
            ("chat", chat_tokens, {}),
            ("generate", generate_tokens, {"assistant_prefix": prefix}),
        ):
            with self.subTest(target=target):
                payload = {
                    "target": target, "prompt": prompt, "system_prompt": system_prompt,
                    "max_new_tokens": 64, **fields,
                }
                response = client.post("/prompt-budget", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json(), {
                    "prompt_tokens": expected_tokens, "prompt_limit": expected_tokens,
                })
                for extra in ({"max_new_tokens": 65}, {"system_prompt": system_prompt + " More."}):
                    response = client.post("/prompt-budget", json={**payload, **extra})
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("Shorten", response.get_json()["error"])
        self.assertFalse(hasattr(model, "last_chat_system_prompt"))

    def test_chat_system_prompt_reaches_both_response_modes(self):
        model = InstructFakeModel()
        client = create_app(model, 4096).test_client()
        page = client.get("/").get_data(as_text=True)
        self.assertIn('id="chat-system-prompt"', page)
        self.assertIn(model.profile.system_prompt, page)

        payload = {"messages": [{"role": "user", "content": "Hi"}]}
        for stream in (False, True):
            with self.subTest(stream=stream):
                prompt = f"Reply in JSON. Stream is {stream}."
                response = client.post(
                    "/chat", json={**payload, "system_prompt": prompt, "stream": stream},
                    buffered=True,
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(model.last_chat_system_prompt, prompt)

        bad = client.post("/chat", json={**payload, "system_prompt": ["Reply in JSON."]})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("system_prompt", bad.get_json()["error"])

    def test_logit_lens_rejects_invalid_top_k(self):
        response = self.client.post("/logit-lens", json={"prompt": "test", "top_k": 11})
        self.assertEqual(response.status_code, 400)
        self.assertIn("top_k", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
