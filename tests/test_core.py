import torch
import pytest

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    sample = "Habari! Karibu NECPRA — habari za leo?"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_model_logits_and_loss_shapes():
    config = ModelConfig(
        vocab_size=256, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0
    )
    model = LanguageModel(config)
    inputs = torch.randint(0, 256, (2, 12))
    targets = torch.randint(0, 256, (2, 12))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 12, 256)
    assert loss is not None and torch.isfinite(loss)


def test_generation_preserves_prompt_and_restores_training_mode():
    config = ModelConfig(
        vocab_size=256, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0
    )
    model = LanguageModel(config)
    model.train()
    prompt = torch.tensor([[72, 105]])
    generated = model.generate(prompt.clone(), max_new_tokens=3, top_k=8)
    assert generated.shape == (1, 5)
    assert torch.equal(generated[:, :2], prompt)
    assert model.training


def test_generation_rejects_invalid_temperature():
    config = ModelConfig(
        vocab_size=256, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0
    )
    with pytest.raises(ValueError):
        LanguageModel(config).generate(torch.tensor([[1]]), 1, temperature=0)
