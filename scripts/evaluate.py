"""Evaluate a saved NECPRA checkpoint on a held-out UTF-8 test corpus."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteTokenizer


def evaluate(model: LanguageModel, token_ids: list[int], device: str) -> tuple[float, int]:
    """Return token-weighted next-byte loss and the number of evaluated targets."""
    block_size = model.config.block_size
    if len(token_ids) < 2:
        raise ValueError("test corpus must contain at least two UTF-8 bytes")

    values = torch.tensor(token_ids, dtype=torch.long)
    total_loss = 0.0
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        # Non-overlapping input windows; each next-token target is scored once.
        for start in range(0, len(values) - 1, block_size):
            inputs = values[start : start + block_size]
            targets = values[start + 1 : start + block_size + 1]
            if inputs.numel() == 0 or targets.numel() == 0:
                continue
            length = min(inputs.numel(), targets.numel())
            inputs = inputs[:length].unsqueeze(0).to(device)
            targets = targets[:length].unsqueeze(0).to(device)
            logits, _ = model(inputs)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_tokens += length

    if total_tokens == 0:
        raise ValueError("test corpus did not contain any next-token targets")
    return total_loss / total_tokens, total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a NECPRA checkpoint on a held-out test file without training"
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--test-file", required=True, type=Path)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if not args.test_file.is_file():
        parser.error(f"test file not found: {args.test_file}")

    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        model = LanguageModel(config)
        model.load_state_dict(checkpoint["model_state"])
        text = args.test_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(f"could not load checkpoint or test data: {exc}")

    tokens = ByteTokenizer().encode(text)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    try:
        loss, count = evaluate(model, tokens, device)
    except ValueError as exc:
        parser.error(str(exc))

    perplexity = math.exp(loss) if loss < 709 else float("inf")
    print(f"test_tokens={count}")
    print(f"test_loss={loss:.6f}")
    print(f"test_perplexity={perplexity:.6f}")
    print(f"device={device}")
    print("Note: byte-level perplexity is a baseline metric, not a measure of answer correctness.")


if __name__ == "__main__":
    main()
