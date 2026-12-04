"""Project-owned byte-level BPE tokenizer with lossless UTF-8 fallback.

IDs 0..255 represent raw bytes. Learned merge tokens are appended in training
order, so every Unicode string remains representable without an unknown token.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer retained for baseline checkpoints."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        if any(type(token_id) is not int or not 0 <= token_id <= 255 for token_id in token_ids):
            raise ValueError("token IDs must be integers between 0 and 255")
        return bytes(token_ids).decode("utf-8", errors="replace")


class ByteBPETokenizer:
    """Trainable byte-pair tokenizer; no external vocabulary or model is used."""

    def __init__(self, tokens: list[bytes], merges: list[tuple[int, int]]) -> None:
        base = [bytes([i]) for i in range(256)]
        if len(tokens) < 256 or tokens[:256] != base:
            raise ValueError("BPE vocabulary must begin with all 256 single-byte tokens")
        if len(tokens) != 256 + len(merges):
            raise ValueError("each merge must add exactly one vocabulary token")
        for rank, pair in enumerate(merges):
            new_id = 256 + rank
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or any(type(part) is not int for part in pair)
                    or any(part < 0 or part >= new_id for part in pair)):
                raise ValueError(f"merge {rank} must reference two earlier token IDs")
            if not isinstance(tokens[new_id], bytes) or tokens[new_id] != tokens[pair[0]] + tokens[pair[1]]:
                raise ValueError(f"vocabulary token {new_id} does not match its merge rule")
        self.tokens = tokens
        self.merges = merges
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        if len(self.merge_ranks) != len(merges):
            raise ValueError("duplicate merge rules are not allowed")
        self.vocab_size = len(tokens)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 512,
              min_frequency: int = 2) -> "ByteBPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must be a list of strings")
        sequences = [list(text.encode("utf-8")) for text in texts if text]
        if not sequences:
            raise ValueError("training texts must contain at least one non-empty document")
        tokens = [bytes([i]) for i in range(256)]
        merges: list[tuple[int, int]] = []
        while len(tokens) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for seq in sequences:
                counts.update(zip(seq, seq[1:]))
            if not counts:
                break
            best_count = max(counts.values())
            if best_count < min_frequency:
                break
            pair = min(pair for pair, count in counts.items() if count == best_count)
            left, right = pair
            new_id = len(tokens)
            tokens.append(tokens[left] + tokens[right])
            merges.append(pair)
            merged_sequences = []
            for seq in sequences:
                out = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                merged_sequences.append(out)
            sequences = merged_sequences
        return cls(tokens, merges)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            candidates = [
                (self.merge_ranks[(ids[i], ids[i + 1])], i)
                for i in range(len(ids) - 1)
                if (ids[i], ids[i + 1]) in self.merge_ranks
            ]
            if not candidates:
                break
            _, index = min(candidates)
            new_id = 256 + self.merge_ranks[(ids[index], ids[index + 1])]
            ids[index:index + 2] = [new_id]
        return ids

    def decode(self, token_ids: list[int]) -> str:
        if any(type(token_id) is not int or not 0 <= token_id < self.vocab_size
               for token_id in token_ids):
            raise ValueError("token ID is outside this tokenizer vocabulary")
        data = b"".join(self.tokens[token_id] for token_id in token_ids)
        return data.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "byte-bpe-v1",
            "tokens": [token.hex() for token in self.tokens[256:]],
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ByteBPETokenizer":
        if not isinstance(payload, dict) or payload.get("type") != "byte-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        try:
            token_hex = payload["tokens"]
            raw_merges = payload["merges"]
            if not isinstance(token_hex, list) or not isinstance(raw_merges, list):
                raise ValueError("tokens and merges must be lists")
            if any(not isinstance(value, str) for value in token_hex):
                raise ValueError("token values must be hexadecimal strings")
            if any(not isinstance(pair, list) or len(pair) != 2 for pair in raw_merges):
                raise ValueError("each merge must be a two-item list")
            tokens = [bytes([i]) for i in range(256)]
            tokens.extend(bytes.fromhex(value) for value in token_hex)
            merges = [tuple(pair) for pair in raw_merges]
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed tokenizer payload") from exc
        return cls(tokens, merges)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
