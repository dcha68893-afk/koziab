import json

import pytest
import torch

from necpra_ai.instruction import encode_instruction, load_approved_examples, make_batch
from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def test_single_turn_loss_masks_prompt_and_keeps_response_targets():
    inputs, labels = encode_instruction(
        {"prompt": "Nisaidie", "response": "Fungua Duka."}, ByteTokenizer(), 128
    )
    assert len(inputs) == len(labels)
    assert any(value == -100 for value in labels)
    assert any(value != -100 for value in labels)


def test_multi_turn_loss_masks_user_turns_and_trains_assistant_turns():
    conversation = {"messages": [
        {"role": "user", "content": "Nimeuza nyanya."},
        {"role": "assistant", "content": "Umeuza kwa kiasi gani?"},
        {"role": "user", "content": "Mia mbili."},
        {"role": "assistant", "content": "KSh 200."},
    ]}
    inputs, labels = encode_instruction(conversation, ByteTokenizer(), 128)
    assert len(inputs) == len(labels)
    assert any(value != -100 for value in labels)
    assert any(value == -100 for value in labels)


def test_instruction_encoding_preserves_latest_response_after_long_context():
    inputs, labels = encode_instruction(
        {"prompt": "long " * 100, "response": "Ndiyo"}, ByteTokenizer(), 32
    )
    assert len(inputs) == 31
    assert any(value != -100 for value in labels)


def test_instruction_encoding_rejects_empty_response():
    with pytest.raises(ValueError):
        encode_instruction({"prompt": "hello", "response": ""}, ByteTokenizer(), 64)


def test_batch_pads_with_ignored_labels():
    x, y = make_batch([([1, 2, 3], [-100, 2, 3])], 2, 8, "cpu")
    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
    assert torch.all(y[:, 3:] == -100)


def test_loader_requires_approved_reviewed_rights(tmp_path):
    row = {
        "id": "one", "language": "sw", "prompt": "Nisaidie.", "response": "Sawa.",
        "source": {"kind": "original", "reference": "authored", "permission": "original",
                   "reviewed_by": "reviewer"},
        "status": "approved",
    }
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_approved_examples(path)[0]["language"] == "sw"
    row["status"] = "pending"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_approved_examples(path)


def test_bpe_instruction_encoding_masks_prompt():
    tokenizer = ByteBPETokenizer.train(["User: habari\nAssistant: karibu"], vocab_size=300)
    inputs, labels = encode_instruction(
        {"prompt": "habari", "response": "karibu"}, tokenizer, 100
    )
    assert len(inputs) == len(labels)
    assert any(token != -100 for token in labels)
