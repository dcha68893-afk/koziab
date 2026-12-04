"""Configuration for the first small decoder-only transformer."""

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.block_size < 2:
            raise ValueError("vocab_size and block_size must be at least 2")
        if self.n_embd <= 0 or self.n_head <= 0 or self.n_layer <= 0:
            raise ValueError("model dimensions must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)
