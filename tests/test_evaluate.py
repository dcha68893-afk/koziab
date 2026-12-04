import pytest
import torch

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from scripts.evaluate import evaluate


def test_evaluate_returns_finite_token_weighted_loss():
    config = ModelConfig(
        vocab_size=256, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0
    )
    model = LanguageModel(config)
    loss, token_count = evaluate(model, list("Habari".encode("utf-8")), "cpu")
    assert torch.isfinite(torch.tensor(loss))
    assert token_count == len("Habari".encode("utf-8")) - 1


def test_evaluate_rejects_too_short_test_data():
    config = ModelConfig(
        vocab_size=256, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0
    )
    with pytest.raises(ValueError, match="at least two"):
        evaluate(LanguageModel(config), [72], "cpu")
