"""Run a saved NECPRA model entirely on the local machine."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline local NECPRA AI text generation")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/first-run.pt"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.new_tokens < 0 or args.temperature <= 0 or args.top_k < 1:
        parser.error("generation settings must be positive (new-tokens may be zero)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        model = LanguageModel(config).to(device)
        model.load_state_dict(checkpoint["model_state"])
        tokenizer = (
            ByteBPETokenizer.from_dict(checkpoint["tokenizer_state"])
            if checkpoint.get("tokenizer") == "byte-bpe-v1"
            else ByteTokenizer()
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(f"could not load compatible checkpoint: {exc}")
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        parser.error("prompt must contain at least one character")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, max_new_tokens=args.new_tokens,
                            temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
