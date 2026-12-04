"""Train the first NECPRA language model using only a local text file."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-file", required=True, type=Path, help="Prepared training text file")
    parser.add_argument("--validation-file", type=Path, help="Optional separate held-out validation text file")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/first-run.pt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    if not args.text_file.is_file():
        parser.error(f"text file not found: {args.text_file}")

    torch.manual_seed(args.seed)
    text = args.text_file.read_text(encoding="utf-8")
    tokens = torch.tensor(ByteTokenizer().encode(text), dtype=torch.long)
    config = ModelConfig()
    if len(tokens) < config.block_size + 2:
        parser.error(f"corpus too short: need at least {config.block_size + 2} bytes")

    split = int(len(tokens) * 0.9)
    train_data, val_data = tokens[:split], tokens[split:]
    if len(val_data) < config.block_size + 1:
        parser.error("validation split too small; provide a larger corpus")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The exclusive upper bound must allow the final valid starting position.
        starts = torch.randint(0, len(source) - config.block_size, (args.batch_size,))
        x = torch.stack([source[i : i + config.block_size] for i in starts])
        y = torch.stack([source[i + 1 : i + config.block_size + 1] for i in starts])
        return x.to(device), y.to(device)

    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch(train_data)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 50 == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_data)
                _, val_loss = model(vx, vy)
            print(
                f"step={step} train_loss={loss.item():.4f} "
                f"validation_loss={val_loss.item():.4f} device={device}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": config.to_dict(),
            "seed": args.seed,
            "steps": args.steps,
            "tokenizer": "utf8-byte-v1",
        },
        args.output,
    )
    print(f"Saved model checkpoint: {args.output}")


if __name__ == "__main__":
    main()
