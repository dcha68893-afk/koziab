# NECPRA conversational dataset standard

Use UTF-8 JSON Lines: one approved conversation object per line.

## Single-turn format

    {
      "id": "unique-example-id",
      "language": "sw",
      "prompt": "Nisaidie kurekodi mauzo.",
      "response": "Fungua Duka na uweke bidhaa pamoja na kiasi.",
      "source": {
        "kind": "original-authored",
        "reference": "NECPRA authored example",
        "permission": "original",
        "reviewed_by": "human-reviewer"
      },
      "status": "approved"
    }

## Multi-turn format

    {
      "id": "unique-conversation-id",
      "language": "mixed",
      "messages": [
        {"role": "user", "content": "Nimeuza nyanya za mia mbili."},
        {"role": "assistant", "content": "Unataka nirekodi mauzo ya KSh 200 ya nyanya?"},
        {"role": "user", "content": "Eeh, hiyo hiyo."},
        {"role": "assistant", "content": "Sawa. Mauzo ya KSh 200 ya nyanya yameandaliwa."}
      ],
      "source": {
        "kind": "original-authored",
        "reference": "NECPRA authored example",
        "permission": "original",
        "reviewed_by": "human-reviewer"
      },
      "status": "approved"
    }

Messages must alternate between user and assistant, start with user and end with assistant. The initial trainer accepts only these two roles.

## Allowed metadata

Language labels: `en`, `sw`, `sheng`, `mixed`.

Permission labels: `original`, `public-domain`, `cc0`, `cc-by`, `consent`. Consent-based records must include a `consent_record` reference. Every record must have a human reviewer and `status: approved`.

## Required practice

- Use original examples, public-domain material, compatible licences, or explicit informed consent.
- Never use private NECPRA messages, financial records, contacts, credentials or production exports as training data.
- Keep names, phone numbers, account identifiers and other personal details out.
- Label English, Kiswahili, Sheng and code-switching honestly.
- Include paraphrases, spelling variation, polite and direct requests, incomplete speech, corrections and multi-turn context only after human review.
- Keep separate held-out evaluation data. Do not train on it or use it to fit the tokenizer.
- Preserve source records and dataset version hashes outside public Git if they contain confidential licensing evidence.

## Validation command

    python scripts/validate_conversation_corpus.py --input-file data/curated/conversations.jsonl --report reports/corpus-validation.json

The validator rejects pending records, missing rights evidence, unsupported language labels, malformed turn order, duplicate conversations and missing consent/reviewer evidence. Passing validation confirms metadata completeness, not answer quality or legal status; a human must still check source rights and correctness.

## Training boundary

The SFT trainer masks user turns and learns from assistant responses. It supports single-turn and multi-turn records, but this initial implementation is not a tool-use trainer and does not establish that the model understands app state or can safely execute transactions.
