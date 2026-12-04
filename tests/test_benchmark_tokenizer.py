import json

import pytest

from necpra_ai.tokenizer import ByteBPETokenizer
from scripts.benchmark_tokenizer import benchmark


def test_benchmark_reports_language_groups_and_round_trips(tmp_path):
    training = ["habari za asubuhi", "habari za asubuhi", "mambo vipi rafiki"]
    tokenizer = ByteBPETokenizer.train(training, vocab_size=300)
    path = tmp_path / "heldout.jsonl"
    path.write_text(
        json.dumps({"language": "sw", "text": "habari rafiki"}) + "\n" +
        json.dumps({"language": "sheng", "text": "mambo vipi"}) + "\n",
        encoding="utf-8",
    )
    result = benchmark(path, tokenizer)
    assert result["total_examples"] == 2
    assert result["languages"]["sw"]["bpe_tokens"] > 0
    assert "byte_to_bpe_reduction_percent" in result["languages"]["sheng"]


def test_benchmark_rejects_malformed_rows(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"language":"sw","text":""}\n', encoding="utf-8")
    tokenizer = ByteBPETokenizer.train(["habari", "habari"], vocab_size=260)
    with pytest.raises(ValueError, match="must not be empty"):
        benchmark(path, tokenizer)
