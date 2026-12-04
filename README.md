# NECPRA AI

**An independently developed, offline-first AI system by NECPRA.**

NECPRA AI is a long-term project to build and own a multilingual conversational intelligence system, beginning with a small language model trained from randomly initialised weights.

Our central product requirement is that **basic AI assistance must work without an internet connection**. The model, tokenizer, inference runtime and approved local knowledge should be available on the device. Internet may be used for optional updates or synchronisation, never as a hidden requirement for ordinary local inference.

## What exists today

- A small decoder-only PyTorch transformer with local text generation.
- A lossless UTF-8 byte tokenizer and a project-owned trainable byte-level BPE tokenizer.
- Local dataset preparation with deterministic document-level train/validation/test splits and a source manifest.
- Local training, checkpoint saving, generation and held-out next-token evaluation.
- A starter synthetic English, Kiswahili, Sheng and mixed-language seed set.
- A reviewed single-turn and multi-turn conversational JSONL standard, validation command and language-by-language tokenizer benchmark.
- Response-only supervised fine-tuning from a NECPRA base checkpoint.
- A local task-evaluation harness for comparing generated answers with a held-out reference set.
- Offline BM25 retrieval over approved local knowledge files, with source-attributed context prompts.
- User-confirmed local memory add/list/update/delete primitives.
- A permission-checked local tool registry with explicit confirmation for consequential actions.

**Important:** the repository is still a research foundation. The model architecture and scripts exist, but no useful trained NECPRA weights, trained instruction-tuned assistant, Android runtime package or measured phone performance are being claimed. The fine-tuning code is implemented, but it has not yet been run on a sufficiently large reviewed dataset. The small synthetic seed is not sufficient to create a capable assistant.

## Offline-first principles

- **Local inference by default:** no hosted AI API or hidden cloud fallback.
- **Local training:** training runs from approved local files after dependencies and data are available.
- **Local knowledge:** approved documents and app data can be indexed on-device.
- **Optional connectivity:** sync and model updates are separate from core inference.
- **Honest boundaries:** offline models cannot know new events or remote account changes until synced.
- **Security:** never commit credentials, private user data or production database exports.

## Repository map

- `docs/` — architecture, roadmap, data policy, offline plan, dataset standard, training runbook and local knowledge/tool guides.
- `configs/` — reproducible model and training configuration.
- `necpra_ai/` — tokenizer, transformer, corpus validation, retrieval, memory and local tool foundations.
- `tests/` — automated tests.
- `scripts/` — local dataset, tokenizer, training, benchmark and evaluation commands.
- `data/` — local-only datasets; raw data is git-ignored.
- `checkpoints/` — local-only model checkpoints; git-ignored.
- `tokenizers/` — local tokenizer artifacts; do not commit generated vocabularies without an explicit release decision.

## Development setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m pytest -q
```

PyTorch is used for tensor operations and training; it is not an external AI service.

## Prepare a language-model corpus

Place approved UTF-8 `.txt` documents under `data/raw/`, separated by blank lines, then run:

```bash
python scripts/prepare_dataset.py --input-dir data/raw --output-dir data/processed
```

This creates deterministic train, validation and test splits plus a source manifest. Inspect the manifest and ensure each split is large enough for the configured context window. Never use the test split for training or tokenizer fitting.

## Train and benchmark the tokenizer

```bash
python scripts/train_tokenizer.py --input-file data/processed/train.txt --vocab-size 512 --output tokenizers/necpra-bpe.json
```

Prepare a separate held-out JSONL file with one `{"language":"sw","text":"..."}` object per line, then compare token efficiency by language:

```bash
python scripts/benchmark_tokenizer.py --tokenizer tokenizers/necpra-bpe.json --test-file data/evaluation/tokenizer-heldout.jsonl --output reports/tokenizer-benchmark.json
```

The BPE vocabulary starts with all 256 possible bytes, so any UTF-8 text remains representable. Benchmark English, Kiswahili, Sheng and mixed text separately; a lower aggregate token count must not hide poor coverage for one language.

## Curate conversational examples

Use the rights-cleared JSONL format in [the conversational dataset standard](docs/CONVERSATION_DATASET.md). Validate before accepting a dataset:

```bash
python scripts/validate_conversation_corpus.py --input-file data/curated/conversations.jsonl --report reports/corpus-validation.json
```

Validation checks required fields, language labels, human review, rights metadata, consent references and duplicates. It does not replace a human review of source rights, privacy or answer correctness. The base model trainer uses next-token prediction. The repository also includes a separate supervised fine-tuning trainer that masks user prompts and learns from assistant responses, including alternating multi-turn conversations.

## Train a first local model

```bash
python scripts/train.py --text-file data/processed/train.txt --validation-file data/processed/validation.txt --tokenizer tokenizers/necpra-bpe.json --steps 500 --output checkpoints/baseline.pt
python scripts/evaluate.py --checkpoint checkpoints/baseline.pt --test-file data/processed/test.txt
python scripts/generate.py --checkpoint checkpoints/baseline.pt --prompt "Habari, NECPRA"
```

The trainer starts from random weights. Perplexity is tokenizer-specific and measures next-token prediction, not whether the assistant understands questions or gives correct answers. Follow [the training runbook](docs/TRAINING_RUNBOOK.md) and record hardware, data manifest, tokenizer, seed, validation results and limitations.

## Supervised instruction fine-tuning

After training a base checkpoint, use the approved conversation JSONL format to fine-tune locally:

```bash
python scripts/train_sft.py --base-checkpoint checkpoints/baseline.pt --train-file data/curated/train.jsonl --validation-file data/curated/validation.jsonl --steps 1000 --output checkpoints/necpra-instruct.pt
python scripts/evaluate_tasks.py --checkpoint checkpoints/necpra-instruct.pt --test-file data/evaluation/assistant-tests.jsonl
```

The trainer calculates loss only on assistant messages and saves the best observed validation checkpoint. The task evaluator reports normalised exact match, which is only a narrow automatic metric and must be supplemented with human semantic review. See [the instruction training guide](docs/INSTRUCTION_TRAINING.md).

## Local knowledge, memory and app tools

The repository includes a local BM25 index for approved TXT/Markdown help content, a user-confirmed SQLite memory prototype for non-sensitive preferences, and a registry for app-owned handlers that checks permissions and confirmation. These are reusable local foundations, not a finished semantic retrieval or NECPRA integration. Production memory must use encrypted app storage, and app handlers must validate arguments and read authoritative local state. See [local knowledge, memory and tools](docs/LOCAL_KNOWLEDGE_MEMORY_TOOLS.md).

## Current status

**Early research foundation — not a finished chatbot.** The next proof points are passing CI, a larger rights-cleared corpus, language-balanced tokenizer results, a reproducible training run, task-level conversational evaluations, and then local Android profiling. Read [the roadmap](docs/ROADMAP.md), [offline-first plan](docs/OFFLINE_FIRST.md), [architecture](docs/ARCHITECTURE.md) and [data policy](docs/DATA_POLICY.md).
