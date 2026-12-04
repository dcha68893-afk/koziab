"""Utilities for supervised instruction fine-tuning with response-only loss."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from necpra_ai.corpus import validate_jsonl
from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def load_approved_examples(path: str | Path) -> list[dict]:
    path = Path(path)
    validate_jsonl(path)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def encode_instruction(example: dict, tokenizer: ByteTokenizer | ByteBPETokenizer,
                       block_size: int) -> tuple[list[int], list[int]]:
    """Encode single-turn or alternating multi-turn dialogue; train only assistant text."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2")
    if "messages" in example:
        messages = example["messages"]
    else:
        messages = [
            {"role": "user", "content": example.get("prompt", "")},
            {"role": "assistant", "content": example.get("response", "")},
        ]
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("conversation must contain at least two messages")
    tokens: list[int] = []
    labels: list[int] = []
    previous_role = None
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role, content = message.get("role"), message.get("content")
        if role not in {"user", "assistant"} or role == previous_role:
            raise ValueError("conversation roles must alternate between user and assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be non-empty")
        header = tokenizer.encode(("User: " if role == "user" else "Assistant: "))
        body = tokenizer.encode(content.strip() + "\n")
        tokens.extend(header + body)
        labels.extend([-100] * len(header) + (body if role == "assistant" else [-100] * len(body)))
        previous_role = role
    # Retain the most recent context and reserve at least one response target.
    tokens = tokens[-block_size:]
    labels = labels[-block_size:]
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("conversation has no assistant target within the context window")
    return tokens[:-1], labels[1:]


def make_batch(examples, batch_size: int, block_size: int, device: str):
    if not examples:
        raise ValueError("no encoded instruction examples")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    chosen = [examples[i] for i in torch.randint(0, len(examples), (batch_size,)).tolist()]
    x = torch.zeros((batch_size, block_size), dtype=torch.long)
    y = torch.full((batch_size, block_size), -100, dtype=torch.long)
    for row, (inputs, labels) in enumerate(chosen):
        length = min(len(inputs), block_size)
        x[row, :length] = torch.tensor(inputs[:length], dtype=torch.long)
        y[row, :length] = torch.tensor(labels[:length], dtype=torch.long)
    if not torch.any(y != -100):
        raise ValueError("batch contains no response targets")
    return x.to(device), y.to(device)
