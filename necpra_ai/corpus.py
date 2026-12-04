"""Validation for consent-first, reviewed conversational training records.

The validator is intentionally strict: unreviewed or unlicensed records never
enter a training-ready dataset by accident.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

SUPPORTED_LANGUAGES = {"en", "sw", "sheng", "mixed"}
SUPPORTED_PERMISSIONS = {"original", "public-domain", "cc0", "cc-by", "consent"}
REQUIRED_SOURCE_FIELDS = {"kind", "reference", "permission"}


def _clean(value: str) -> str:
    return unicodedata.normalize("NFC", " ".join(value.split()))


def validate_records(records: Iterable[dict]) -> dict:
    """Validate records and return counts; raise ValueError on any unsafe row."""
    ids: set[str] = set()
    fingerprints: set[str] = set()
    languages: Counter[str] = Counter()
    count = 0
    for line_number, row in enumerate(records, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: each record must be a JSON object")
        required = {"id", "language", "prompt", "response", "source", "status"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"line {line_number}: missing fields: {', '.join(sorted(missing))}")
        record_id = row["id"]
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"line {line_number}: id must be a non-empty string")
        if record_id in ids:
            raise ValueError(f"line {line_number}: duplicate id {record_id!r}")
        ids.add(record_id)
        language = row["language"]
        if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"line {line_number}: unsupported language label {language!r}")
        if row["status"] != "approved":
            raise ValueError(f"line {line_number}: record {record_id!r} is not approved")
        prompt, response = row["prompt"], row["response"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"line {line_number}: prompt must be non-empty text")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"line {line_number}: response must be non-empty text")
        source = row["source"]
        if not isinstance(source, dict) or REQUIRED_SOURCE_FIELDS - source.keys():
            raise ValueError(f"line {line_number}: source needs kind, reference and permission")
        if not all(isinstance(source[key], str) and source[key].strip()
                   for key in REQUIRED_SOURCE_FIELDS):
            raise ValueError(f"line {line_number}: source fields must be non-empty strings")
        if source["permission"] not in SUPPORTED_PERMISSIONS:
            raise ValueError(f"line {line_number}: permission is not an approved rights basis")
        if source["permission"] == "consent" and not source.get("consent_record"):
            raise ValueError(f"line {line_number}: consent records need consent_record")
        if not isinstance(source.get("reviewed_by"), str) or not source["reviewed_by"].strip():
            raise ValueError(f"line {line_number}: record must identify its human reviewer")
        fingerprint = hashlib.sha256(
            (_clean(prompt).casefold() + "\0" + _clean(response).casefold()).encode("utf-8")
        ).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError(f"line {line_number}: duplicate prompt/response pair")
        fingerprints.add(fingerprint)
        languages[language] += 1
        count += 1
    if count == 0:
        raise ValueError("dataset contains no records")
    return {"records": count, "languages": dict(sorted(languages.items()))}


def validate_jsonl(path: str | Path) -> dict:
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
    return validate_records(records)
