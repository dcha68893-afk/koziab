from pathlib import Path

import pytest

from necpra_ai.data import prepare_dataset


def test_prepare_dataset_normalises_deduplicates_and_splits_by_document(tmp_path: Path):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    raw.mkdir()
    (raw / "english.txt").write_text(
        "This is an English training document with enough characters.\n\n"
        "Hii ni sentensi ya Kiswahili yenye maneno ya kutosha.\n\n"
        "This is a Sheng example, niko sawa na tunajenga pamoja.\n\n"
        "This is an English training document with enough characters.\n\n"
        "A fourth distinct document with enough words for testing.\n\n"
        "A fifth distinct document with enough words for testing.\n",
        encoding="utf-8",
    )
    (raw / "more.txt").write_text(
        "\ufeffA sixth document with enough content to be retained.\r\n\r\n"
        "Short\r\n",
        encoding="utf-8",
    )

    report = prepare_dataset(raw, output, seed=7)

    assert report.source_files == 2
    assert report.unique_documents == 6
    assert report.duplicate_documents == 1
    assert report.rejected_documents == 1
    assert report.train_documents + report.validation_documents + report.test_documents == 6
    train = (output / "train.txt").read_text(encoding="utf-8")
    validation = (output / "validation.txt").read_text(encoding="utf-8")
    test = (output / "test.txt").read_text(encoding="utf-8")
    assert "Kiswahili" in train + validation + test
    assert "Sheng" in train + validation + test
    assert len({train, validation, test}) == 3
    assert (output / "manifest.json").is_file()


def test_prepare_dataset_is_deterministic(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for index in range(12):
        (raw / f"{index}.txt").write_text(
            f"Document number {index} contains enough text for this test.",
            encoding="utf-8",
        )
    first = tmp_path / "first"
    second = tmp_path / "second"
    prepare_dataset(raw, first, seed=123)
    prepare_dataset(raw, second, seed=123)
    for filename in ("train.txt", "validation.txt", "test.txt", "manifest.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_prepare_dataset_requires_three_unique_documents(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "only.txt").write_text(
        "Only one valid document exists in this small test corpus.",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="At least three unique"):
        prepare_dataset(raw, tmp_path / "processed")
