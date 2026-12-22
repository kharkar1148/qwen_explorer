"""Pure-NumPy inference for Qwen2.5-0.5B.

NumPy performs the matrix math, safetensors reads the weights, and tokenizers
converts between text and token IDs. No PyTorch or Transformers runtime is used.

The model's bfloat16 weights are converted to float32 for NumPy compatibility.
Allow roughly 2 GB for weights, plus memory for prompts and calculations.
"""

import json
import time
from pathlib import Path

import ml_dtypes  # Registers NumPy's bfloat16 dtype used by the downloaded weights.
import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from .profiles import format_prompt, get_profile


class Qwen2Numpy:
    """Small, readable Qwen2 decoder that runs its math with NumPy arrays."""

    def __init__(self, model_dir, mode="base", trace_shapes=False):
        """Read model files and optionally print tensor shapes during the first pass."""
        self.model_dir = Path(model_dir)
        self.mode = mode
        self.profile = get_profile(mode)
        self.trace_shapes = trace_shapes
        self._trace_this_forward = False
        self._shape_trace_done = False
        required_files = ("config.json", "tokenizer.json", "model.safetensors")
        missing = [name for name in required_files if not (self.model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {self.profile.label} model files in {self.model_dir}: "
                f"{', '.join(missing)}. Run "
                f"`poetry run qwen-download-model --mode {self.mode}` first, "
                "or pass a valid --model-dir."
            )
        with (self.model_dir / "config.json").open(encoding="utf-8") as file:
            self.config = json.load(file)

        if self.config.get("model_type") != "qwen2":
            raise ValueError("This script currently supports Qwen2 models only.")
        if not self.config.get("tie_word_embeddings", False):
            raise ValueError("This script expects tied input/output embeddings.")

        # Model shape: the width of each token's internal number-list (vector).
        self.hidden_size = self.config["hidden_size"]
        # Number of repeated transformer blocks. Each block processes the text.
        self.num_layers = self.config["num_hidden_layers"]
        # Attention heads let the model focus on different relationships in text.
        self.num_heads = self.config["num_attention_heads"]
        # Key/value heads store attention information; Qwen shares them across
        # several attention heads to reduce memory use (grouped-query attention).
        self.num_kv_heads = self.config["num_key_value_heads"]
        # Width of each attention head; all head widths together equal hidden_size.
        self.head_dim = self.hidden_size // self.num_heads
        # Width of the larger intermediate layer inside each transformer block.
        self.intermediate_size = self.config["intermediate_size"]
        # Tiny stability constant used when normalizing values in each block.
        self.rms_norm_eps = self.config["rms_norm_eps"]
        # RoPE frequency base; controls how token positions are represented.
        self.rope_theta = self.config.get("rope_theta", 10000.0)
        # Maximum number of token positions the model was configured to handle.
        self.context_limit = self.config.get("max_position_embeddings", 32768)
        # Special token ID that marks the end of generated text.
        self.eos_token_id = self.config.get("eos_token_id")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")

        print(
            f"Model mode: {self.profile.label} ({self.mode})\n"
            "Model settings: "
            f"hidden width={self.hidden_size}, layers={self.num_layers}, "
            f"attention heads={self.num_heads}, key/value heads={self.num_kv_heads}, "
            f"head width={self.head_dim}, feed-forward width={self.intermediate_size}, "
            f"vocabulary size={self.config['vocab_size']}, "
            f"maximum context={self.context_limit} tokens",
            flush=True,
        )

        # Tokenizer turns readable text into the integer IDs the model processes.
        print("Loading tokenizer ...", flush=True)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        print("Tokenizer ready.", flush=True)
        self.weights = {}
        self._load_weights(self.model_dir / "model.safetensors")

        # RoPE means rotary position embedding: it adds token order by rotating
        # pairs of values. These base frequencies are reused for every request.
        half = self.head_dim // 2
        self.rope_inv_freq = 1.0 / (
            self.rope_theta ** (np.arange(half, dtype=np.float32) / half)
        )

    def _load_weights(self, weights_path):
        """Read tensors one at a time and convert bfloat16 values to float32."""
        if not weights_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        print(f"Reading bfloat16 weights from {weights_path} ...", flush=True)
        # Loading one tensor at a time avoids holding both the complete bfloat16
        # file and a complete float32 copy in memory at once.
        with safe_open(str(weights_path), framework="np") as file:
            for name in file.keys():
                self.weights[name] = file.get_tensor(name).astype(np.float32)
        print(f"Loaded {len(self.weights)} tensors as float32.", flush=True)

    def _weight(self, name):
        """Return a named model tensor, with a clearer error if it is absent."""
        try:
            return self.weights[name]
        except KeyError as error:
            raise ValueError(f"Required model tensor is missing: {name}") from error

    def _log_shape(self, label, values):
        """Print one tensor's shape and data type during the optional shape trace."""
        if self._trace_this_forward:
            print(f"      {label}: shape={values.shape}, dtype={values.dtype}", flush=True)

    def _linear(self, values, name):
        """Apply a stored linear layer: input times weight transpose, plus bias."""
        weight = self._weight(name + ".weight")
        result = values @ weight.T
        if self._trace_this_forward:
            print(
                f"      matrix multiply {name}: input {values.shape} @ "
                f"transposed weight {weight.T.shape} -> output {result.shape} "
                f"(stored weight {weight.shape})",
                flush=True,
            )
        bias_name = name + ".bias"
        if bias_name in self.weights:
            result = result + self.weights[bias_name]
        return result

    def _rms_norm(self, values, weight_name):
        """RMSNorm scales activations by their root-mean-square size."""
        weight = self._weight(weight_name)
        self._log_shape(f"RMS normalization scale {weight_name}", weight)
        scale = np.reciprocal(
            np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + self.rms_norm_eps)
        )
        result = values * scale * weight
        self._log_shape("normalized values", result)
        return result

    @staticmethod
    def _rotate_half(values):
        """Rotate the two halves of each vector, as required by Qwen2 RoPE."""
        first, second = np.split(values, 2, axis=-1)
        return np.concatenate((-second, first), axis=-1)

    def _apply_rope(self, values, positions):
        """Rotate query/key values by their positions so the model knows word order."""
        # RoPE rotates query/key vectors by a position-dependent angle. Repeating
        # each frequency across both halves matches the model's trained layout.
        angles = np.outer(positions.astype(np.float32), self.rope_inv_freq)
        angles = np.concatenate((angles, angles), axis=-1)[:, None, :]
        return values * np.cos(angles) + self._rotate_half(values) * np.sin(angles)

    @staticmethod
    def _softmax(values, axis=-1):
        """Turn scores into probabilities that add up to one along an axis."""
        shifted = values - np.max(values, axis=axis, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=axis, keepdims=True)

    def _attention(self, query, key, value, past_key, past_value, positions):
        """Grouped-query attention; Qwen2 shares K/V heads across query heads."""
        query = query.reshape(-1, self.num_heads, self.head_dim)
        key = key.reshape(-1, self.num_kv_heads, self.head_dim)
        value = value.reshape(-1, self.num_kv_heads, self.head_dim)
        self._log_shape("query vectors before position rotation", query)
        self._log_shape("key vectors before position rotation", key)
        self._log_shape("value vectors", value)
        query = self._apply_rope(query, positions)
        key = self._apply_rope(key, positions)

        if past_key is not None:
            key = np.concatenate((past_key, key), axis=0)
            value = np.concatenate((past_value, value), axis=0)

        # Group query heads next to their shared key/value head. The einsum
        # computes dot products across every query-token/key-token pair.
        groups = self.num_heads // self.num_kv_heads
        query = query.reshape(query.shape[0], self.num_kv_heads, groups, self.head_dim)
        scores = np.einsum("tkgd,skd->kgts", query, key, optimize=True)
        scores *= 1.0 / np.sqrt(self.head_dim)
        self._log_shape("attention scores (key/value head, group, query token, key token)", scores)

        # During prompt processing, later tokens cannot look at future tokens.
        # During one-token-at-a-time generation, every cached token is in the past.
        if query.shape[0] > 1:
            query_positions = positions[:, None]
            key_positions = np.arange(key.shape[0])[None, :]
            future_mask = key_positions > query_positions
            scores = np.where(future_mask[None, None, :, :], -np.inf, scores)

        probabilities = self._softmax(scores, axis=-1)
        attended = np.einsum("kgts,skd->tkgd", probabilities, value, optimize=True)
        attended = attended.reshape(-1, self.hidden_size)
        self._log_shape("attention result combined across heads", attended)
        self._log_shape("cached keys", key)
        self._log_shape("cached values", value)
        return attended, key, value

    def forward(self, token_ids, past_key_values=None, hidden_state_callback=None):
        """Process tokens; optionally report each layer's final-position vector."""
        # Detailed per-operation dimensions are shown for the first model pass
        # only; later generated tokens use the same operations with sequence size 1.
        self._trace_this_forward = self.trace_shapes and not self._shape_trace_done
        if self._trace_this_forward:
            print("Shape trace: following tensor dimensions through the first pass:", flush=True)
        token_ids = np.asarray(token_ids, dtype=np.int64)
        self._log_shape("input token IDs", token_ids)
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[0]
        positions = np.arange(past_length, past_length + len(token_ids), dtype=np.int64)
        embedding = self._weight("model.embed_tokens.weight")
        self._log_shape("embedding table (vocabulary, hidden width)", embedding)
        hidden = embedding[token_ids]
        self._log_shape("token embeddings (tokens, hidden width)", hidden)
        if hidden_state_callback is not None:
            # Copy just the final prompt position; no full sequence is retained.
            hidden_state_callback("embeddings", hidden[-1].copy())
        new_key_values = []

        for layer_index in range(self.num_layers):
            prefix = f"model.layers.{layer_index}."
            if self._trace_this_forward:
                print(f"    Transformer layer {layer_index + 1}/{self.num_layers}", flush=True)
            residual = hidden
            normalized = self._rms_norm(hidden, prefix + "input_layernorm.weight")

            # Attention projects each token into query, key, and value vectors.
            q = self._linear(normalized, prefix + "self_attn.q_proj")
            k = self._linear(normalized, prefix + "self_attn.k_proj")
            v = self._linear(normalized, prefix + "self_attn.v_proj")
            past_key, past_value = (
                (None, None) if past_key_values is None else past_key_values[layer_index]
            )
            attended, layer_key, layer_value = self._attention(
                q, k, v, past_key, past_value, positions
            )
            new_key_values.append((layer_key, layer_value))
            hidden = residual + self._linear(attended, prefix + "self_attn.o_proj")

            # The feed-forward block uses SiLU(gate) * up, then projects down.
            residual = hidden
            normalized = self._rms_norm(hidden, prefix + "post_attention_layernorm.weight")
            gate = self._linear(normalized, prefix + "mlp.gate_proj")
            up = self._linear(normalized, prefix + "mlp.up_proj")
            silu_gate = gate / (1.0 + np.exp(-gate))
            hidden = residual + self._linear(
                silu_gate * up,
                prefix + "mlp.down_proj",
            )
            if hidden_state_callback is not None:
                # This is the layer output before the model's final RMSNorm.
                hidden_state_callback(f"layer {layer_index + 1}", hidden[-1].copy())

        hidden = self._rms_norm(hidden, "model.norm.weight")
        # The model config says input/output embeddings are tied, so the same
        # embedding matrix is also used to score every possible next token.
        logits = hidden[-1] @ embedding.T
        self._log_shape("next-token scores (one score per vocabulary token)", logits)
        if self._trace_this_forward:
            self._shape_trace_done = True
            self._trace_this_forward = False
        return logits, new_key_values

    def logit_lens(self, prompt, top_k=5, assistant_prefix=""):
        """Show each layer's top next-token guesses using the shared output head.

        The Logit Lens is a diagnostic: it applies the model's final RMSNorm and
        output projection to intermediate layer vectors to see how predictions
        change through the network. These are probes, not separate model outputs.
        In Instruct mode, assistant_prefix pre-fills the assistant's turn.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if top_k > self.config["vocab_size"]:
            raise ValueError("top_k cannot exceed the model vocabulary size.")

        encoded = self.tokenizer.encode(
            format_prompt(prompt, self.mode, assistant_prefix),
            add_special_tokens=True,
        )
        if not encoded.ids:
            raise ValueError("The prompt produced no tokens.")
        if len(encoded.ids) > self.context_limit:
            raise ValueError(
                f"Prompt exceeds the model's {self.context_limit}-token context."
            )

        print(
            f"Logit Lens: forwarding {len(encoded.ids)} prompt tokens and collecting "
            f"the last-position vector from embeddings plus {self.num_layers} layers ...",
            flush=True,
        )
        hidden_states = []

        def remember_state(layer_name, vector):
            hidden_states.append((layer_name, vector))

        # Reuse the normal forward pass; the callback only observes activations.
        self.forward(encoded.ids, hidden_state_callback=remember_state)

        # This model ties its input embeddings and output head, as checked at load.
        # Each vector is normalized with the final RMSNorm before projection to vocab.
        lm_head_weight = self._weight("model.embed_tokens.weight")
        results = []
        for layer_name, vector in hidden_states:
            normalized = self._rms_norm(vector[None, :], "model.norm.weight")[0]
            layer_logits = normalized @ lm_head_weight.T
            probabilities = self._softmax(layer_logits)

            if top_k == len(probabilities):
                top_ids = np.arange(len(probabilities))
            else:
                top_ids = np.argpartition(layer_logits, -top_k)[-top_k:]
            top_ids = top_ids[np.argsort(layer_logits[top_ids])[::-1]]

            top_tokens = []
            for token_id in top_ids:
                token_id = int(token_id)
                top_tokens.append({
                    "token_id": token_id,
                    # Keep special-token spellings visible for diagnostic use.
                    "token": self.tokenizer.decode([token_id], skip_special_tokens=False),
                    "probability": float(probabilities[token_id]),
                })
            results.append({"layer": layer_name, "top_tokens": top_tokens})

        print(f"Logit Lens: projected {len(results)} layer vectors to vocabulary scores.", flush=True)
        return results

    @staticmethod
    def _choose_token(logits, temperature, top_p, random_generator):
        """Select the next token, either highest-scoring or by controlled sampling."""
        if temperature == 0:
            return int(np.argmax(logits))

        probabilities = Qwen2Numpy._softmax(logits / temperature)
        # Nucleus (top-p) sampling keeps the smallest high-probability set whose
        # total probability reaches top_p, then samples from that set.
        order = np.argsort(probabilities)[::-1]
        cumulative = np.cumsum(probabilities[order])
        remove = cumulative - probabilities[order] >= top_p
        probabilities[order[remove]] = 0.0
        probabilities /= probabilities.sum()
        return int(random_generator.choice(len(probabilities), p=probabilities))

    def generate(self, prompt, max_new_tokens=128, temperature=0.7, top_p=0.9,
                 assistant_prefix=""):
        """Generate text and return its timing/speed metrics along with token counts.

        In Instruct mode, generation continues after assistant_prefix when given.
        """
        generation_started = time.perf_counter()
        print("\nRequest: converting prompt text into token IDs ...", flush=True)
        encoded = self.tokenizer.encode(
            format_prompt(prompt, self.mode, assistant_prefix),
            add_special_tokens=True,
        )
        input_ids = encoded.ids
        print(f"Request: prompt contains {len(input_ids)} tokens.", flush=True)
        if not input_ids:
            raise ValueError("The prompt produced no tokens.")
        if len(input_ids) + max_new_tokens > self.context_limit:
            raise ValueError(
                f"Prompt plus output exceeds the model's {self.context_limit}-token context."
            )

        # This cache keeps each layer's prior key/value vectors. Without it, each
        # new token would need to recompute the entire prompt and prior output.
        print("Prompt pass: running the model over the input tokens ...", flush=True)
        prompt_processing_started = time.perf_counter()
        logits, cache = self.forward(input_ids)
        prompt_processing_seconds = time.perf_counter() - prompt_processing_started
        print(
            f"Prompt pass complete in {prompt_processing_seconds * 1000:.1f} ms; "
            "the final prompt position provides the first next-token scores.",
            flush=True,
        )
        decoding_started = time.perf_counter()
        random_generator = np.random.default_rng()
        output_ids = []
        first_token_time = None
        print(f"Generation: selecting up to {max_new_tokens} new tokens ...", flush=True)
        for token_index in range(max_new_tokens):
            next_id = self._choose_token(logits, temperature, top_p, random_generator)
            if self.eos_token_id is not None and next_id == self.eos_token_id:
                print("Generation: model produced the end-of-text token.", flush=True)
                break
            if first_token_time is None:
                first_token_time = time.perf_counter()
            output_ids.append(next_id)
            # There is no need to run the model again after the final requested
            # token; the next-token scores would not be used.
            if token_index + 1 < max_new_tokens:
                logits, cache = self.forward([next_id], past_key_values=cache)
            if len(output_ids) % 10 == 0:
                elapsed = time.perf_counter() - decoding_started
                print(
                    f"Generation progress: {len(output_ids)} tokens; "
                    f"{len(output_ids) / elapsed:.2f} tokens/s so far.",
                    flush=True,
                )

        finished = time.perf_counter()
        decode_seconds = finished - decoding_started
        total_seconds = finished - generation_started
        generated_tokens = len(output_ids)
        metrics = {
            # Includes tokenization, prompt processing, and choosing the first token.
            "time_to_first_token_ms": (
                (first_token_time - generation_started) * 1000
                if first_token_time is not None
                else None
            ),
            # Time for the model to process the input prompt (tokenization excluded).
            "prompt_processing_ms": prompt_processing_seconds * 1000,
            # Input tokens processed per second during the prompt pass.
            "prompt_tokens_per_second": (
                len(input_ids) / prompt_processing_seconds
                if prompt_processing_seconds > 0
                else 0.0
            ),
            # Output tokens per second, measured after prompt processing is complete.
            "tokens_per_second": (
                generated_tokens / decode_seconds if decode_seconds > 0 else 0.0
            ),
            "decode_ms": decode_seconds * 1000,
            "total_ms": total_seconds * 1000,
        }
        print(
            f"Generation complete: {generated_tokens} tokens in "
            f"{metrics['total_ms']:.1f} ms total.",
            flush=True,
        )
        token_details = [
            {
                "token_id": int(token_id),
                "text": self.tokenizer.decode([int(token_id)], skip_special_tokens=False),
            }
            for token_id in output_ids
        ]
        return (
            self.tokenizer.decode(output_ids, skip_special_tokens=True),
            len(input_ids),
            generated_tokens,
            metrics,
            token_details,
        )
