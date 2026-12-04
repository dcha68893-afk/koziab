"""Validation for consent-first, reviewed conversational training records."""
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


def _validate_messages(messages, line_number: int) -> None:
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"line {line_number}: messages must contain at least two turns")
    previous_role = None
    for turn_number, message in enumerate(messages, start=1):
        if not isinstance(message, dict) or not {"role", "content"} <= message.keys():
            raise ValueError(f"line {line_number}: message {turn_number} needs role and content")
        role, content = message["role"], message["content"]
        if not isinstance(role, str) or role not in {"user", "assistant"}:
            raise ValueError(f"line {line_number}: only user and assistant roles are supported")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {line_number}: message content must be non-empty text")
        if role == previous_role:
            raise ValueError(f"line {line_number}: user and assistant turns must alternate")
        previous_role = role
    if messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        raise ValueError(f"line {line_number}: conversation must start with user and end with assistant")


def validate_records(records: Iterable[dict]) -> dict:
    ids: set[str] = set()
    fingerprints: set[str] = set()
    languages: Counter[str] = Counter()
    count = 0
    for line_number, row in enumerate(records, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: each record must be a JSON object")
        required = {"id", "language", "source", "status"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"line {line_number}: missing fields: {', '.join(sorted(missing))}")
        has_pair = "prompt" in row and "response" in row
        has_messages = "messages" in row
        if has_pair == has_messages:
            raise ValueError(f"line {line_number}: provide either prompt/response or messages")
        if has_pair:
            if not isinstance(row["prompt"], str) or not row["prompt"].strip():
                raise ValueError(f"line {line_number}: prompt must be non-empty text")
            if not isinstance(row["response"], str) or not row["response"].strip():
                raise ValueError(f"line {line_number}: response must be non-empty text")
            content_for_hash = _clean(row["prompt"]) + "\0" + _clean(row["response"])
        else:
            _validate_messages(row["messages"], line_number)
            content_for_hash = "\0".join(
                message["role"] + ":" + _clean(message["content"]) for message in row["messages"]
            )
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
        source = row["source"]
        if not isinstance(source, dict) or not REQUIRED_SOURCE_FIELDS <= source.keys():
            raise ValueError(f"line {line_number}: source needs kind, reference and permission")
        if not all(isinstance(source[key], str) and source[key].strip()
                   for key in REQUIRED_SOURCE_FIELDS):
            raise ValueError(f"line {line_number}: source fields must be non-empty strings")
        permission = source["permission"]
        if permission not in SUPPORTED_PERMISSIONS:
            raise ValueError(f"line {line_number}: permission is not an approved rights basis")
        if permission == "consent" and not source.get("consent_record"):
            raise ValueError(f"line {line_number}: consent records need consent_record")
        if not isinstance(source.get("reviewed_by"), str) or not source["reviewed_by"].strip():
            raise ValueError(f"line {line_number}: record must identify its human reviewer")
        fingerprint = hashlib.sha256(content_for_hash.casefold().encode("utf-8")).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError(f"line {line_number}: duplicate conversation")
        fingerprints.add(fingerprint)
        languages[language] += 1
        count += 1
    if count == 0:
        raise ValueError("dataset contains no records")
    return {"records": count, "languages": dict(sorted(languages.items()))}


def validate_jsonl(path: str | Path) -> dict:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
    return validate_records(records)
