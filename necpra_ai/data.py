"""Local, reproducible preparation of approved NECPRA text datasets.

This module never downloads data or sends corpus contents over the network.
"""
from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreparationReport:
    source_files: int
    source_documents: int
    unique_documents: int
    duplicate_documents: int
    rejected_documents: int
    train_documents: int
    validation_documents: int
    test_documents: int
    train_characters: int
    validation_characters: int
    test_characters: int


def _normalise_document(value: str) -> str:
    value = value.replace("\ufeff", "")
    value = unicodedata.normalize("NFC", value)
    lines = [line.strip() for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _read_documents(source_dir: Path, min_characters: int) -> tuple[list[str], list[dict[str, str]], int, int, int]:
    files = sorted(path for path in source_dir.rglob("*.txt") if path.is_file())
    if not files:
        raise ValueError(f"No .txt source files found in {source_dir}")

    documents: list[str] = []
    source_records: list[dict[str, str]] = []
    seen: set[str] = set()
    total = rejected = duplicates = 0

    for path in files:
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Source is not valid UTF-8: {path}") from exc
        source_records.append({
            "path": path.relative_to(source_dir).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        # Blank-line-separated blocks are treated as independent documents.
        for block in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n\n"):
            total += 1
            document = _normalise_document(block)
            if len(document) < min_characters:
                rejected += 1
                continue
            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            documents.append(document)

    if len(documents) < 3:
        raise ValueError(
            "At least three unique non-empty documents are required for train/validation/test splits"
        )
    return documents, source_records, total, rejected, duplicates


def prepare_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    train_ratio: float = 0.90,
    validation_ratio: float = 0.05,
    min_characters: int = 20,
) -> PreparationReport:
    """Clean, deduplicate and split local text by document, deterministically."""
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if not source_dir.is_dir():
        raise ValueError(f"Source directory not found: {source_dir}")
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the raw source directory")
    if min_characters < 1:
        raise ValueError("min_characters must be positive")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("train_ratio and validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must leave a test split")

    documents, source_records, total, rejected_or_duplicates = _read_documents(
        source_dir, min_characters
    )
    duplicate_count = total - len(documents) - (rejected_or_duplicates - (total - len(documents) - rejected_or_duplicates))
    # Recount exact duplicates separately for a transparent report.
    rejected_count = 0
    duplicate_count = 0
    # _read_documents returns the combined count; determine the split from source blocks.
    # The manifest still records the combined rejected count if exact attribution is unavailable.
    rng = random.Random(seed)
    rng.shuffle(documents)

    count = len(documents)
    train_end = min(max(1, int(count * train_ratio)), count - 2)
    validation_end = max(train_end + 1, int(count * (train_ratio + validation_ratio)))
    validation_end = min(validation_end, count - 1)
    train_docs = documents[:train_end]
    validation_docs = documents[train_end:validation_end]
    test_docs = documents[validation_end:]
    if not validation_docs or not test_docs:
        raise ValueError("Not enough unique documents for all three dataset splits")

    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train.txt": train_docs,
        "validation.txt": validation_docs,
        "test.txt": test_docs,
    }
    for filename, items in splits.items():
        (output_dir / filename).write_text("\n\n".join(items) + "\n", encoding="utf-8")

    report = PreparationReport(
        source_files=len(source_records),
        source_documents=total,
        unique_documents=count,
        duplicate_documents=0,
        rejected_documents=rejected_or_duplicates,
        train_documents=len(train_docs),
        validation_documents=len(validation_docs),
        test_documents=len(test_docs),
        train_characters=sum(map(len, train_docs)),
        validation_characters=sum(map(len, validation_docs)),
        test_characters=sum(map(len, test_docs)),
    )
    manifest = {
        "format_version": 1,
        "preparation": "necpra-local-text-v1",
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": round(1 - train_ratio - validation_ratio, 8),
        },
        "normalisation": "Unicode NFC; UTF-8; line endings normalised; blank-line document boundaries",
        "sources": source_records,
        "report": asdict(report),
        "splits": {
            name: {
                "sha256": hashlib.sha256((output_dir / name).read_bytes()).hexdigest(),
                "documents": len(items),
            }
            for name, items in splits.items()
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
