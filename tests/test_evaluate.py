import pytest
import torch

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from scripts.evaluate import evaluate


def test_evaluation_scores_every_next_token_once_with_context():
    config = ModelConfig(vocab_size=16, block_size=4, n_embd=8, n_head=2, n_layer=1, dropout=0)
    model = LanguageModel(config)
    loss, count = evaluate(model, [1, 2, 3, 4, 5, 6, 7, 8, 9], "cpu")
    assert count == 8
    assert loss > 0


def test_evaluation_rejects_too_short_input():
    config = ModelConfig(vocab_size=16, block_size=4, n_embd=8, n_head=2, n_layer=1)
    with pytest.raises(ValueError):
        evaluate(LanguageModel(config), [1], "cpu")
