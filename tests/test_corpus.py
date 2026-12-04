import pytest

from necpra_ai.corpus import validate_records


def good_record(record_id="sample-1", language="sw"):
    return {
        "id": record_id,
        "language": language,
        "prompt": "Nisaidie kurekodi mauzo.",
        "response": "Andika bidhaa na kiasi kilichouzwa.",
        "source": {
            "kind": "original-authored",
            "reference": "NECPRA research seed",
            "permission": "original",
            "reviewed_by": "human-reviewer",
        },
        "status": "approved",
    }


def test_accepts_approved_multilingual_record():
    report = validate_records([good_record()])
    assert report == {"records": 1, "languages": {"sw": 1}}


@pytest.mark.parametrize("change", [
    {"status": "pending"},
    {"language": "unknown"},
    {"source": {"kind": "copied", "reference": "web", "permission": "unknown", "reviewed_by": "reviewer"}},
])
def test_rejects_unapproved_or_unlabelled_records(change):
    row = good_record()
    row.update(change)
    with pytest.raises(ValueError):
        validate_records([row])


def test_consent_requires_a_consent_record():
    row = good_record()
    row["source"]["permission"] = "consent"
    with pytest.raises(ValueError, match="consent_record"):
        validate_records([row])


def test_rejects_duplicate_prompt_response_pairs():
    with pytest.raises(ValueError, match="duplicate"):
        validate_records([good_record("one"), good_record("two")])


def test_rejects_empty_dataset():
    with pytest.raises(ValueError):
        validate_records([])
