"""A transparent UTF-8 byte tokenizer used as the first baseline."""

from __future__ import annotations


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer with IDs in the range 0..255.

    This deliberately simple baseline avoids an external pretrained vocabulary.
    A learned subword tokenizer is planned once the data pipeline is ready.
    """

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        try:
            return bytes(token_ids).decode("utf-8", errors="replace")
        except (ValueError, TypeError) as exc:
            raise ValueError("token IDs must be integers between 0 and 255") from exc
