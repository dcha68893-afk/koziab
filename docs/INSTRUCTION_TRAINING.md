# NECPRA supervised instruction training

The base transformer learns next-token prediction. This stage adds supervised fine-tuning from an existing NECPRA checkpoint. It supports single-turn prompt/response records and alternating multi-turn user/assistant conversations. The loss is calculated only on assistant content, not user prompts.

## Data and safeguards

Use the approved JSONL format in CONVERSATION_DATASET.md. Every record must have a human reviewer, source permission and approved status. Keep train, validation and final task-test files separate. Do not use private NECPRA user messages or financial records.

Single-turn records use prompt and response fields. Multi-turn records use a messages array, alternating user and assistant roles, starting with user and ending with assistant. Only those two roles are accepted by this initial trainer.

## Run

    python scripts/train_sft.py --base-checkpoint checkpoints/baseline.pt --train-file data/curated/train.jsonl --validation-file data/curated/validation.jsonl --steps 1000 --output checkpoints/necpra-instruct.pt

The trainer loads the base checkpoint and matching tokenizer, masks user text in the loss, evaluates validation loss and saves the best observed validation checkpoint. It records the base checkpoint hash and training metadata.

## Task evaluation

Prepare a separate human-reviewed JSONL file with prompt and expected_response fields:

    python scripts/evaluate_tasks.py --checkpoint checkpoints/necpra-instruct.pt --test-file data/evaluation/assistant-tests.jsonl

This reports normalised exact match and generated answers. Exact match is a narrow metric and cannot establish semantic correctness. Human review and labelled tests for intent, paraphrase, ambiguity, factuality, language switching and safe tool use remain required.
