#!/usr/bin/env python3
"""Inspect how a prompt's next-token predictions change across Qwen2 layers.

Run from the project folder, for example:
    poetry run qwen-logit-lens --prompt "The sun rises in the" --top-k 5

Use --trace-shapes to also print matrix/vector dimensions during the shared
forward pass. The Logit Lens is a probe of intermediate states, not a second
generation method and not a guarantee that each intermediate guess is meaningful.
"""

import argparse
from pathlib import Path

from .model import Qwen2Numpy
from .paths import DEFAULT_MODEL_DIR


def main():
    """Load Qwen, run the Logit Lens diagnostic, and print ranked token guesses."""
    parser = argparse.ArgumentParser(
        description="Show top next-token guesses from each Qwen2 layer."
    )
    parser.add_argument("--prompt", required=True, help="Text prompt to inspect.")
    parser.add_argument("--top-k", type=int, default=5, help="Guesses to show per layer.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Folder containing the local Qwen config, tokenizer, and weights.",
    )
    parser.add_argument(
        "--trace-shapes",
        action="store_true",
        help="Print tensor dimensions during the shared forward pass.",
    )
    args = parser.parse_args()

    model = Qwen2Numpy(args.model_dir, trace_shapes=args.trace_shapes)
    results = model.logit_lens(args.prompt, top_k=args.top_k)

    print("\nLogit Lens results (probabilities are within each layer's vocabulary distribution):")
    for result in results:
        print(f"\n{result['layer']}:")
        for rank, candidate in enumerate(result["top_tokens"], start=1):
            print(
                f"  {rank}. token_id={candidate['token_id']:<6} "
                f"probability={candidate['probability']:.2%} "
                f"token={candidate['token']!r}"
            )


if __name__ == "__main__":
    main()
