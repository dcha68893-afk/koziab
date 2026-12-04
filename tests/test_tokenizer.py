import pytest

from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def test_byte_tokenizer_round_trip():
    text = "Habari, dunia! Kiswahili na Sheng — こんにちは"
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_round_trip_for_kiswahili_sheng_and_unicode():
    texts = [
        "Habari za asubuhi. Uko aje?",
        "Niko poa, twende kazi.",
        "Nipe kilo mbili za nyanya.",
        "Habari za asubuhi. Uko aje?",
    ]
    tokenizer = ByteBPETokenizer.train(texts, vocab_size=320, min_frequency=2)
    sample = "Habari! Niko poa — twende kazi. こんにちは"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample
    assert tokenizer.vocab_size <= 320
    assert all(0 <= token < tokenizer.vocab_size for token in tokenizer.encode(sample))


def test_bpe_save_load_preserves_encoding(tmp_path):
    texts = ["mambo vipi rafiki", "mambo vipi rafiki", "karibu sana"]
    tokenizer = ByteBPETokenizer.train(texts, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = ByteBPETokenizer.load(path)
    sample = "mambo vipi, rafiki!"
    assert loaded.encode(sample) == tokenizer.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_bpe_rejects_invalid_training_settings():
    with pytest.raises(ValueError):
        ByteBPETokenizer.train(["hello"], vocab_size=255)
