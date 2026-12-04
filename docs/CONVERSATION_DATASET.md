# NECPRA conversational dataset standard

This is the review gate for future instruction-following and dialogue training.
It does not claim that instruction tuning is already implemented.

## Record format

Use UTF-8 JSON Lines: one JSON object per line.

```json
{
  "id": "unique-example-id",
  "language": "en",
  "prompt": "How do I record a cash sale?",
  "response": "Open Duka, choose Record Sale, then enter the amount.",
  "source": {
    "kind": "original-authored",
    "reference": "NECPRA authored example",
    "permission": "original",
    "reviewed_by": "human-reviewer"
  },
  "status": "approved"
}
```

Allowed language labels are `en`, `sw`, `sheng`, and `mixed`. Permission
must be `original`, `public-domain`, `cc0`, `cc-by`, or `consent`.
Consent-based records must include a `consent_record` reference. Every record
must have a human reviewer and `status: approved`.

## Required practice

- Use original examples, public-domain material, compatible licences, or explicit informed consent.
- Never use private NECPRA messages, financial records, contacts, credentials, or production exports as training data.
- Keep names, phone numbers, account identifiers and other personal details out; anonymise only where lawful and appropriate.
- Label English, Kiswahili, Sheng and code-switching honestly. Do not label a machine translation as native speech.
- Include paraphrases, spelling variation, polite and direct requests, incomplete speech, corrections and multi-turn context only after human review.
- Keep a separate held-out evaluation set. Do not train on it or use it to tune the tokenizer.
- Preserve source records and dataset version hashes outside public Git if they contain confidential licensing evidence.

## Validation command

```bash
python scripts/validate_conversation_corpus.py --input-file data/curated/conversations.jsonl --report reports/corpus-validation.json
```

The validator rejects pending records, missing rights evidence, duplicate examples,
unsupported language labels and unreviewed entries. Passing validation confirms
metadata completeness, not factual quality or legal advice; a human must still
check source rights and response correctness.

## Current limitation

The current transformer is a next-token language model. This JSONL format is a
curation standard, not an instruction-tuning trainer. A dialogue/instruction
training objective, multi-turn packing, and task-specific evaluations remain
separate engineering milestones.
