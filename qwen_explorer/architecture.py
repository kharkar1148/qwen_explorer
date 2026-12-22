"""Model architecture metadata for the interactive Architecture tab.

The shapes below match the NumPy forward pass in model.py for a sequence of
`tokens` token vectors. The numbers come from the loaded Qwen2 config, so the
same code works for Base and Instruct modes.

Each layer repeats the same operation graph, but its learned weights are
different. weight_stats() summarizes the real tensors from model.weights so the
Architecture tab can show layer-specific numbers instead of identical cards.
"""

import numpy as np

DEFAULT_CONFIG = {
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
}


LAYER_TENSOR_SPECS = {
    "attn_rmsnorm": {
        "weight": "input_layernorm.weight",
        "weight_shape": ("hidden",),
        "bias": None,
    },
    "q_proj": {
        "weight": "self_attn.q_proj.weight",
        "weight_shape": ("q_width", "hidden"),
        "bias": "self_attn.q_proj.bias",
        "bias_shape": ("q_width",),
    },
    "k_proj": {
        "weight": "self_attn.k_proj.weight",
        "weight_shape": ("kv_width", "hidden"),
        "bias": "self_attn.k_proj.bias",
        "bias_shape": ("kv_width",),
    },
    "v_proj": {
        "weight": "self_attn.v_proj.weight",
        "weight_shape": ("kv_width", "hidden"),
        "bias": "self_attn.v_proj.bias",
        "bias_shape": ("kv_width",),
    },
    "o_proj": {
        "weight": "self_attn.o_proj.weight",
        "weight_shape": ("hidden", "hidden"),
        "bias": None,
    },
    "mlp_rmsnorm": {
        "weight": "post_attention_layernorm.weight",
        "weight_shape": ("hidden",),
        "bias": None,
    },
    "gate_proj": {
        "weight": "mlp.gate_proj.weight",
        "weight_shape": ("ffn", "hidden"),
        "bias": None,
    },
    "up_proj": {
        "weight": "mlp.up_proj.weight",
        "weight_shape": ("ffn", "hidden"),
        "bias": None,
    },
    "down_proj": {
        "weight": "mlp.down_proj.weight",
        "weight_shape": ("hidden", "ffn"),
        "bias": None,
    },
}

GLOBAL_TENSOR_SPECS = {
    "token_embedding": {
        "weight": "model.embed_tokens.weight",
        "weight_shape": ("vocab", "hidden"),
        "bias": None,
    },
    "final_rmsnorm": {
        "weight": "model.norm.weight",
        "weight_shape": ("hidden",),
        "bias": None,
    },
    "lm_head": {
        "weight": "model.embed_tokens.weight",
        "weight_shape": ("vocab", "hidden"),
        "bias": None,
    },
}


def _tensor_stats(array):
    """Summarize one weight tensor with cheap float32 statistics."""
    values = np.asarray(array, dtype=np.float32)
    absolute = np.abs(values)
    return {
        "shape": [int(size) for size in values.shape],
        "elements": int(values.size),
        "rms": float(np.sqrt(np.mean(values * values))),
        "abs_mean": float(np.mean(absolute)),
        "max_abs": float(np.max(absolute)) if values.size else 0.0,
    }


def _tensor_name_stats(weights, name, cache):
    """Return cached stats for a named tensor, or None if it is absent."""
    if not name or name not in weights:
        return None
    if name not in cache:
        cache[name] = _tensor_stats(weights[name])
    return cache[name]


def architecture_weight_stats(weights):
    """Compute per-layer and global weight statistics from the loaded model."""
    if not isinstance(weights, dict) or not weights:
        return {}
    layer_numbers = set()
    for name in weights:
        if name.startswith("model.layers."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_numbers.add(int(parts[2]))
    if not layer_numbers and "model.layers.0.input_layernorm.weight" not in weights:
        return {}

    tensor_cache = {}
    layers = {}
    for layer_number in sorted(layer_numbers):
        prefix = f"model.layers.{layer_number}"
        ops = {}
        total_elements = 0
        square_sum = 0.0
        abs_sum = 0.0
        max_abs = 0.0
        for op_id, spec in LAYER_TENSOR_SPECS.items():
            entry = {
                "weight": _tensor_name_stats(
                    weights, f"{prefix}.{spec['weight']}", tensor_cache
                ),
                "bias": None,
            }
            if spec["bias"]:
                entry["bias"] = _tensor_name_stats(
                    weights, f"{prefix}.{spec['bias']}", tensor_cache
                )
            for part in ("weight", "bias"):
                stats = entry[part]
                if stats:
                    elements = stats["elements"]
                    total_elements += elements
                    square_sum += (stats["rms"] ** 2) * elements
                    abs_sum += stats["abs_mean"] * elements
                    max_abs = max(max_abs, stats["max_abs"])
            ops[op_id] = entry
        layers[layer_number + 1] = {
            "layer": layer_number + 1,
            "prefix": prefix,
            "parameter_count": total_elements,
            "weight_rms": (
                float(np.sqrt(square_sum / total_elements)) if total_elements else None
            ),
            "weight_abs_mean": abs_sum / total_elements if total_elements else None,
            "weight_max_abs": max_abs if total_elements else None,
            "ops": ops,
        }

    global_ops = {}
    for op_id, spec in GLOBAL_TENSOR_SPECS.items():
        global_ops[op_id] = {
            "weight": _tensor_name_stats(weights, spec["weight"], tensor_cache),
            "bias": None,
        }
    return {"layers": layers, "global_ops": global_ops}


def _flatten_stats(entry):
    """Flatten nested weight/bias stats for the JSON response."""
    weight = entry.get("weight") or {}
    bias = entry.get("bias") or {}
    return {
        "weight_elements": weight.get("elements"),
        "weight_rms": weight.get("rms"),
        "weight_abs_mean": weight.get("abs_mean"),
        "weight_max_abs": weight.get("max_abs"),
        "bias_elements": bias.get("elements"),
        "bias_rms": bias.get("rms"),
        "bias_abs_mean": bias.get("abs_mean"),
        "bias_max_abs": bias.get("max_abs"),
    }


def architecture_info(config=None, tokens=8, stats=None):
    """Return resolved model dimensions and the layer-by-layer operation graph."""
    merged = dict(DEFAULT_CONFIG)
    if isinstance(config, dict):
        for key in DEFAULT_CONFIG:
            if key in config:
                merged[key] = config[key]
    hidden = int(merged["hidden_size"])
    num_layers = int(merged["num_hidden_layers"])
    num_heads = int(merged["num_attention_heads"])
    num_kv_heads = int(merged["num_key_value_heads"])
    intermediate = int(merged["intermediate_size"])
    vocab = int(merged["vocab_size"])
    context_limit = int(merged["max_position_embeddings"])
    head_dim = hidden // num_heads
    groups = num_heads // num_kv_heads
    rope_theta = float(merged["rope_theta"])
    rms_eps = float(merged["rms_norm_eps"])

    if isinstance(tokens, bool) or not isinstance(tokens, int):
        raise ValueError('"tokens" must be an integer.')
    if not 1 <= tokens <= context_limit:
        raise ValueError(f'"tokens" must be from 1 to {context_limit}.')

    dims = {
        "T": tokens,
        "hidden": hidden,
        "heads": num_heads,
        "kv_heads": num_kv_heads,
        "groups": groups,
        "head_dim": head_dim,
        "q_width": num_heads * head_dim,
        "kv_width": num_kv_heads * head_dim,
        "ffn": intermediate,
        "vocab": vocab,
    }

    def shape(*keys):
        return [dims[key] for key in keys]

    def op(op_id, name, category, short, formula, shape_in, shape_out,
           summary, detail, tip):
        return {
            "id": op_id,
            "name": name,
            "category": category,
            "short": short,
            "formula": formula,
            "input_shape": shape_in,
            "output_shape": shape_out,
            "summary": summary,
            "detail": detail,
            "tip": tip,
        }

    embedding_ops = [
        op(
            "token_embedding",
            "Token embedding lookup",
            "Embedding",
            "x = E[token_ids]",
            "x[t] = E[ token_id[t] ]",
            shape("T"),
            shape("T", "hidden"),
            "Turn each token ID into a learned vector of width hidden.",
            "The embedding table E has one row per vocabulary token. Looking up a "
            "row is not a matrix multiply: it simply selects the vector stored for "
            "that token ID. This table is tied to the output head later.",
            f"E has {vocab:,} rows × {hidden} columns, so every token starts as "
            f"{hidden} numbers.",
        ),
    ]

    layer_ops = [
        op(
            "attn_rmsnorm",
            "RMSNorm (before attention)",
            "Normalization",
            "x / RMS(x) · γ",
            "rms = sqrt(mean(x²) + ε)\ny = (x / rms) · γ",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Rescale each token vector using its root-mean-square size.",
            "RMSNorm divides every vector by the square root of its mean squared "
            "value, then multiplies by a learned per-dimension scale γ. Unlike "
            "LayerNorm it does not subtract the mean. It keeps activations at a "
            "stable scale before the big matrix multiplications.",
            f"ε = {rms_eps:g} prevents division by zero. Each layer has its own "
            f"learned γ vector of length {hidden}.",
        ),
        op(
            "q_proj",
            "Query projection (Q)",
            "Linear projection",
            "Q = X · W_qᵀ + b_q",
            "Q = X · W_qᵀ + b_q",
            shape("T", "hidden"),
            shape("T", "heads", "head_dim"),
            "Project each token into query vectors that describe what it is looking for.",
            "A learned linear layer maps the normalized token vector to one query "
            "vector per attention head. Queries are compared with keys to decide "
            "which other tokens a token should pay attention to.",
            f"{num_heads} heads × {head_dim} dimensions = {head_dim * num_heads} "
            f"query values per token, then reshaped to [{tokens}, {num_heads}, {head_dim}].",
        ),
        op(
            "k_proj",
            "Key projection (K)",
            "Linear projection",
            "K = X · W_kᵀ + b_k",
            "K = X · W_kᵀ + b_k",
            shape("T", "hidden"),
            shape("T", "kv_heads", "head_dim"),
            "Project each token into key vectors that describe what it offers.",
            "Keys are what queries match against. Qwen2.5-0.5B uses grouped-query "
            "attention: only two key heads are computed, and each KV head is shared "
            "by seven query heads. This makes the KV cache much smaller.",
            f"{num_kv_heads} KV heads × {head_dim} = {num_kv_heads * head_dim} "
            f"outputs per token. Keys are cached during generation.",
        ),
        op(
            "v_proj",
            "Value projection (V)",
            "Linear projection",
            "V = X · W_vᵀ + b_v",
            "V = X · W_vᵀ + b_v",
            shape("T", "hidden"),
            shape("T", "kv_heads", "head_dim"),
            "Project each token into value vectors that carry the information to mix.",
            "Values are the content that gets combined by the attention weights. "
            "Like keys, values use only the small set of KV heads and are stored in "
            "the KV cache for later tokens.",
            f"{num_kv_heads} KV heads × {head_dim} = {num_kv_heads * head_dim} "
            f"outputs per token.",
        ),
        op(
            "rope",
            "RoPE (rotary position)",
            "Position encoding",
            "rotate Q, K by position θ",
            "angles = position · θ_inv_freq\nq' = rotate(q, angles)\nk' = rotate(k, angles)",
            shape("T", "heads", "head_dim"),
            shape("T", "heads", "head_dim"),
            "Rotate pairs of Q/K dimensions by an angle based on token position.",
            "Rotary Position Embedding rotates the query and key vectors in pairs. "
            "When a query and key are dotted, the rotation angle depends on their "
            "relative distance, so the model learns word order without adding a "
            "separate position vector. V is not rotated.",
            f"Applied to Q ({num_heads} heads) and K ({num_kv_heads} heads). "
            f"rope_theta = {rope_theta:g} controls the frequency base.",
        ),
        op(
            "attention_scores",
            "Attention scores (QKᵀ)",
            "Matrix multiply",
            "S = Q · Kᵀ / √d",
            "S = Q · Kᵀ / sqrt(head_dim)",
            shape("T", "heads", "head_dim"),
            shape("kv_heads", "groups", "T", "T"),
            "Compare every query with every key to score token-to-token attention.",
            "Each query is dotted with the keys of its head group. Dividing by "
            "sqrt(head_dim) keeps dot products from growing with head width. The "
            "grouped layout is (KV heads, query heads per KV head, query tokens, "
            "key tokens) = "
            f"({num_kv_heads}, {groups}, {tokens}, {tokens}).",
            f"Per head this is a {tokens}×{tokens} score matrix. Grouped-query "
            f"attention repeats each KV head across {groups} query heads.",
        ),
        op(
            "causal_mask",
            "Causal mask",
            "Masking",
            "S[i, j] = -∞ if j > i",
            "S[i, j] = -∞ if j > i\nS[i, j] = S[i, j] otherwise",
            shape("kv_heads", "groups", "T", "T"),
            shape("kv_heads", "groups", "T", "T"),
            "Stop each token from looking at future tokens.",
            "Before softmax, scores for key positions after the current query "
            "position are set to negative infinity. Their attention probability "
            "then becomes zero. During one-token cached decoding every cached key "
            "is already in the past, so no mask is needed.",
            "This is why the model is autoregressive: token i only depends on "
            "tokens 0 through i.",
        ),
        op(
            "attention_softmax",
            "Softmax over keys",
            "Probability",
            "P = softmax(S, axis=keys)",
            "P[i, j] = exp(S[i, j]) / Σ_k exp(S[i, k])",
            shape("kv_heads", "groups", "T", "T"),
            shape("kv_heads", "groups", "T", "T"),
            "Turn raw attention scores into probabilities that sum to one.",
            "Softmax is applied row by row along the key-token axis. The "
            "implementation subtracts the row maximum first so the exponential "
            "never overflows. Masked future positions have probability zero.",
            f"Every query token's row over {tokens} keys adds up to 1.0.",
        ),
        op(
            "attention_weighted_sum",
            "Weighted sum of values",
            "Matrix multiply",
            "O = P · V",
            "O = P · V",
            shape("kv_heads", "groups", "T", "T"),
            shape("T", "hidden"),
            "Mix each token's value vectors using its attention probabilities.",
            "For every query token, its probability row weights all key tokens' "
            "value vectors and adds them up. The results from all query heads are "
            "concatenated back into a single vector of width hidden.",
            f"P is [{num_kv_heads}, {groups}, {tokens}, {tokens}] and V is "
            f"[{tokens}, {num_kv_heads}, {head_dim}]. The result reshapes to "
            f"[{tokens}, {hidden}] ({num_heads} heads × {head_dim}).",
        ),
        op(
            "o_proj",
            "Output projection (O)",
            "Linear projection",
            "Y = O · W_oᵀ + b_o",
            "Y = O · W_oᵀ + b_o",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Mix the attention heads' outputs and write them back to the residual stream.",
            "After concatenating the heads, this learned linear layer lets each "
            "position combine information from all heads and produces the update "
            "that attention will add to the token vector.",
            f"Width stays {hidden} in and {hidden} out.",
        ),
        op(
            "residual_attn",
            "Residual add (attention)",
            "Residual",
            "x = x + Y",
            "x = x + Y",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Add the attention update to the original token vectors.",
            "The residual connection keeps the incoming vector intact and lets "
            "attention add a learned update. This gives every layer a direct path "
            "back to earlier layers and makes optimization easier.",
            "The running vector is called the residual stream. Every sublayer "
            "reads from it and writes an update back into it.",
        ),
        op(
            "mlp_rmsnorm",
            "RMSNorm (before MLP)",
            "Normalization",
            "x / RMS(x) · γ",
            "rms = sqrt(mean(x²) + ε)\ny = (x / rms) · γ",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Normalize the residual stream again before the feed-forward block.",
            "This is the same RMSNorm operation as before attention, but with its "
            "own learned scale γ for the feed-forward sublayer.",
            f"ε = {rms_eps:g}; input and output are both [{tokens}, {hidden}].",
        ),
        op(
            "gate_proj",
            "Gate projection",
            "Linear projection",
            "G = X · W_gateᵀ + b_gate",
            "G = X · W_gateᵀ + b_gate",
            shape("T", "hidden"),
            shape("T", "ffn"),
            "Expand each token into a wider space for the gating branch of the MLP.",
            "The gate branch decides how much of each expanded feature passes "
            "through. It is elementwise combined with the up branch after SiLU.",
            f"Hidden width {hidden} expands to feed-forward width {intermediate} "
            f"(about {intermediate / hidden:.1f}× wider).",
        ),
        op(
            "up_proj",
            "Up projection",
            "Linear projection",
            "U = X · W_upᵀ + b_up",
            "U = X · W_upᵀ + b_up",
            shape("T", "hidden"),
            shape("T", "ffn"),
            "Expand into a second parallel branch that supplies candidate features.",
            "The up projection runs in parallel with the gate projection. Its "
            "features are multiplied elementwise by the activated gate values.",
            f"Output width is {intermediate}, matching the gate branch.",
        ),
        op(
            "silu",
            "SiLU activation",
            "Activation",
            "silu(G) = G · sigmoid(G)",
            "silu(G) = G · sigmoid(G) = G / (1 + e^(-G))",
            shape("T", "ffn"),
            shape("T", "ffn"),
            "Apply a smooth nonlinear gating function to the gate values.",
            "SiLU multiplies each value by its own sigmoid. Around zero it bends "
            "smoothly, strongly negative values are suppressed, and large positive "
            "values pass through almost unchanged.",
            f"Applied elementwise to all {intermediate} gate values per token.",
        ),
        op(
            "gated_multiply",
            "Gated multiply",
            "Elementwise",
            "H = silu(G) ⊙ U",
            "H = silu(G) ⊙ U",
            shape("T", "ffn"),
            shape("T", "ffn"),
            "Multiply the activated gate by the up projection element by element.",
            "This is the gated MLP pattern: the gate branch scales each up-branch "
            "feature. The symbol ⊙ means elementwise multiplication of two vectors "
            "or matrices with the same shape.",
            f"Both operands are [{tokens}, {intermediate}]; the result keeps that shape.",
        ),
        op(
            "down_proj",
            "Down projection",
            "Linear projection",
            "M = H · W_downᵀ + b_down",
            "M = H · W_downᵀ + b_down",
            shape("T", "ffn"),
            shape("T", "hidden"),
            "Project the wide feed-forward result back down to hidden width.",
            "This learned linear layer mixes the gated features and compresses "
            "them back to the size of the residual stream so they can be added to it.",
            f"Compresses {intermediate} values per token back to {hidden}.",
        ),
        op(
            "residual_mlp",
            "Residual add (MLP)",
            "Residual",
            "x = x + M",
            "x = x + M",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Add the feed-forward update to the residual stream to finish the layer.",
            "The output of this addition is the input to the next transformer "
            "layer. One layer therefore applies attention, then a gated MLP, each "
            "adding into the same residual stream.",
            f"The complete block is repeated {num_layers} times with different "
            f"learned weights.",
        ),
    ]

    output_ops = [
        op(
            "final_rmsnorm",
            "Final RMSNorm",
            "Normalization",
            "x / RMS(x) · γ",
            "rms = sqrt(mean(x²) + ε)\ny = (x / rms) · γ",
            shape("T", "hidden"),
            shape("T", "hidden"),
            "Normalize the residual stream one final time after all layers.",
            "The last layer's output still has its own scale. This final RMSNorm "
            "uses the model-level learned γ and puts the vector into the range "
            "expected by the output projection.",
            "The logit lens applies this same final RMSNorm to every layer's "
            "vector when making its guesses.",
        ),
        op(
            "lm_head",
            "Output projection (vocabulary scores)",
            "Linear projection",
            "logits = h_final · Eᵀ",
            "logits = h[-1] · Eᵀ",
            shape("hidden"),
            shape("vocab"),
            "Score every vocabulary token as the next token from the final vector.",
            "Only the last token position's normalized vector is used. Because "
            "the input embedding table E is tied, the same matrix is transposed to "
            "produce one score per vocabulary token. No bias is used here.",
            f"The result is a vector of {vocab:,} logits: one raw score for every "
            f"possible next token.",
        ),
        op(
            "sampling",
            "Softmax and token selection",
            "Probability",
            "p = softmax(logits / temperature)",
            "p = softmax(logits / temperature)\nnext_id = argmax(p)  # temperature 0\nnext_id ~ top_p(p)   # otherwise",
            shape("vocab"),
            shape("vocab"),
            "Turn scores into probabilities and choose the next token.",
            "Temperature 0 selects the highest-scoring token greedily. Otherwise "
            "logits are divided by the temperature and nucleus (top-p) sampling "
            "keeps the smallest set of likely tokens whose probabilities reach "
            "top_p before sampling one. The chosen token is appended and the model "
            "runs again with the updated KV cache.",
            "In chat mode generation stops at the end-of-turn token <|im_end|>.",
        ),
    ]

    stats = stats if isinstance(stats, dict) else {}
    stats_layers = stats.get("layers") if isinstance(stats.get("layers"), dict) else {}
    stats_global = (
        stats.get("global_ops") if isinstance(stats.get("global_ops"), dict) else {}
    )

    layers = []
    for layer_index in range(num_layers):
        prefix = f"model.layers.{layer_index}"
        layer_stats = stats_layers.get(layer_index + 1, {})
        layer_op_stats = layer_stats.get("ops", {}) if isinstance(layer_stats, dict) else {}
        op_entries = {}
        fallback_parameters = 0
        for op_id, spec in LAYER_TENSOR_SPECS.items():
            weight_shape = shape(*spec["weight_shape"])
            bias_shape = shape(*spec["bias_shape"]) if spec.get("bias_shape") else None
            parameter_count = 1
            for size in weight_shape:
                parameter_count *= size
            if bias_shape:
                for size in bias_shape:
                    parameter_count *= size
            fallback_parameters += parameter_count
            entry = {
                "tensor_prefix": prefix,
                "weight_name": f"{prefix}.{spec['weight']}",
                "weight_shape": weight_shape,
                "bias_name": f"{prefix}.{spec['bias']}" if spec.get("bias") else None,
                "bias_shape": bias_shape,
            }
            entry.update(_flatten_stats(layer_op_stats.get(op_id, {})))
            op_entries[op_id] = entry
        layers.append({
            "layer": layer_index + 1,
            "prefix": prefix,
            "parameter_count": layer_stats.get("parameter_count") or fallback_parameters,
            "weight_rms": layer_stats.get("weight_rms"),
            "weight_abs_mean": layer_stats.get("weight_abs_mean"),
            "weight_max_abs": layer_stats.get("weight_max_abs"),
            "ops": op_entries,
        })

    global_ops = {}
    for op_id, spec in GLOBAL_TENSOR_SPECS.items():
        entry = {
            "weight_name": spec["weight"],
            "weight_shape": shape(*spec["weight_shape"]),
            "bias_name": None,
            "bias_shape": None,
        }
        entry.update(_flatten_stats(stats_global.get(op_id, {})))
        global_ops[op_id] = entry

    return {
        "model_name": "Qwen2.5-0.5B",
        "dimensions": {
            "hidden_size": hidden,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "group_size": groups,
            "intermediate_size": intermediate,
            "vocab_size": vocab,
            "context_limit": context_limit,
            "rope_theta": rope_theta,
            "rms_norm_eps": rms_eps,
            "tokens": tokens,
        },
        "sequence_length": tokens,
        "stages": [
            {
                "id": "embedding",
                "label": "Input & embedding",
                "repeat": 1,
                "note": "Token IDs are looked up in the embedding table to create the input vectors.",
                "ops": embedding_ops,
            },
            {
                "id": "layer",
                "label": "Transformer layer",
                "repeat": num_layers,
                "note": (
                    "Every layer runs this exact sequence, but each layer has its own "
                    "learned weights. Pick a layer below to compare its tensors and "
                    "weight statistics."
                ),
                "ops": layer_ops,
            },
            {
                "id": "output",
                "label": "Final norm & output",
                "repeat": 1,
                "note": "After all layers, the last vector is normalized and projected to vocabulary scores.",
                "ops": output_ops,
            },
        ],
        "layers": layers,
        "global_ops": global_ops,
    }
