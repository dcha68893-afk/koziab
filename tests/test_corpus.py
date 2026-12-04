import pytest

from necpra_ai.corpus import validate_records


def record(record_id="sample-1"):
    return {
        "id": record_id,
        "language": "sw",
        "prompt": "Nisaidie kurekodi mauzo.",
        "response": "Andika bidhaa na kiasi kilichouzwa.",
        "source": {"kind": "original-authored", "reference": "NECPRA seed",
                   "permission": "original", "reviewed_by": "reviewer"},
        "status": "approved",
    }


def test_accepts_approved_single_turn_record():
    assert validate_records([record()])["records"] == 1


def test_accepts_alternating_multi_turn_record():
    row = record()
    row.pop("prompt")
    row.pop("response")
    row["messages"] = [
        {"role": "user", "content": "Nimeuza nyanya."},
        {"role": "assistant", "content": "Umeuza kwa kiasi gani?"},
        {"role": "user", "content": "Mia mbili."},
        {"role": "assistant", "content": "Nimekuelewa, KSh 200."},
    ]
    assert validate_records([row])["languages"] == {"sw": 1}


def test_rejects_non_alternating_turns():
    row = record()
    row.pop("prompt")
    row.pop("response")
    row["messages"] = [
        {"role": "user", "content": "Habari."},
        {"role": "user", "content": "Uko aje?"},
        {"role": "assistant", "content": "Poa."},
    ]
    with pytest.raises(ValueError, match="alternate"):
        validate_records([row])


def test_rejects_unapproved_record():
    row = record()
    row["status"] = "pending"
    with pytest.raises(ValueError, match="not approved"):
        validate_records([row])


def test_consent_requires_consent_record():
    row = record()
    row["source"]["permission"] = "consent"
    with pytest.raises(ValueError, match="consent_record"):
        validate_records([row])


def test_rejects_duplicate_conversations():
    with pytest.raises(ValueError, match="duplicate"):
        validate_records([record("one"), record("two")])


def test_rejects_empty_dataset():
    with pytest.raises(ValueError):
        validate_records([])
