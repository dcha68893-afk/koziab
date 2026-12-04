"""Supervised instruction fine-tuning for NECPRA's locally owned base model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from necpra_ai.config import ModelConfig
from necpra_ai.instruction import encode_instruction, load_approved_examples, make_batch
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def content_fingerprint(row: dict) -> str:
    if "messages" in row:
        content = [{"role": item["role"], "content": " ".join(item["content"].split()).casefold()}
                   for item in row["messages"]]
    else:
        content = [
            {"role": "user", "content": " ".join(row["prompt"].split()).casefold()},
            {"role": "assistant", "content": " ".join(row["response"].split()).casefold()},
        ]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune NECPRA AI on approved prompt/response examples")
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--validation-file", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/necpra-instruct.pt"))
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("steps, batch-size and learning-rate must be positive")
    for path in (args.base_checkpoint, args.train_file, args.validation_file):
        if not path.is_file():
            parser.error(f"required file not found: {path}")

    try:
        checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        tokenizer = (
            ByteBPETokenizer.from_dict(checkpoint["tokenizer_state"])
            if checkpoint.get("tokenizer") == "byte-bpe-v1"
            else ByteTokenizer()
        )
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("checkpoint tokenizer vocabulary does not match model configuration")
        train_rows = load_approved_examples(args.train_file)
        val_rows = load_approved_examples(args.validation_file)
        train_hashes = {content_fingerprint(row) for row in train_rows}
        val_hashes = {content_fingerprint(row) for row in val_rows}
        if train_hashes & val_hashes:
            raise ValueError("training and validation files contain duplicate conversation content")
        train_examples = [encode_instruction(row, tokenizer, config.block_size) for row in train_rows]
        val_examples = [encode_instruction(row, tokenizer, config.block_size) for row in val_rows]
    except (OSError, UnicodeDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(f"could not prepare fine-tuning data: {exc}")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def training_loss():
        x, y = make_batch(train_examples, args.batch_size, config.block_size, device)
        logits, _ = model(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), ignore_index=-100)

    def validation_loss() -> float:
        total_loss = 0.0
        total_targets = 0
        for start in range(0, len(val_examples), args.batch_size):
            batch = val_examples[start:start + args.batch_size]
            x = torch.zeros((len(batch), config.block_size), dtype=torch.long)
            y = torch.full((len(batch), config.block_size), -100, dtype=torch.long)
            for index, (inputs, labels) in enumerate(batch):
                length = min(len(inputs), config.block_size)
                x[index, :length] = torch.tensor(inputs[:length], dtype=torch.long)
                y[index, :length] = torch.tensor(labels[:length], dtype=torch.long)
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            total_loss += float(F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=-100, reduction="sum"
            ).item())
            total_targets += int((y != -100).sum().item())
        if total_targets == 0:
            raise ValueError("validation data contains no assistant response targets")
        return total_loss / total_targets

    best_validation = float("inf")
    best_state = None
    for step in range(1, args.steps + 1):
        model.train()
        loss = training_loss()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                measured_validation = validation_loss()
            print(f"step={step} train_loss={loss.item():.4f} validation_loss={measured_validation:.4f}")
            if measured_validation < best_validation:
                best_validation = measured_validation
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}

    if best_state is None:
        parser.error("no validation checkpoint was produced")
    result = {
        "model_state": best_state,
        "model_config": config.to_dict(),
        "tokenizer": checkpoint.get("tokenizer", "utf8-byte-v1"),
        "tokenizer_state": checkpoint.get("tokenizer_state"),
        "training_objective": "supervised-instruction-v1",
        "base_checkpoint_sha256": hashlib.sha256(args.base_checkpoint.read_bytes()).hexdigest(),
        "train_data_sha256": hashlib.sha256(args.train_file.read_bytes()).hexdigest(),
        "validation_data_sha256": hashlib.sha256(args.validation_file.read_bytes()).hexdigest(),
        "train_examples": len(train_examples),
        "validation_examples": len(val_examples),
        "seed": args.seed,
        "steps": args.steps,
        "best_validation_loss": best_validation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    print(f"best_validation_loss={best_validation:.6f}")
    print(f"saved_checkpoint={args.output}")


if __name__ == "__main__":
    main()
