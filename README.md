# NECPRA AI

**An independently developed, offline-first AI system by NECPRA.**

NECPRA AI is a long-term project to build and own a multilingual conversational intelligence system, beginning with a small language model trained from randomly initialised weights.

Our central product requirement is that **basic AI assistance must work without an internet connection**. The model, tokenizer, inference runtime and approved local knowledge should be available on the device. Internet may be used for optional updates or synchronisation, never as a hidden requirement for ordinary local inference.

## First milestone

Build a reproducible small decoder-only language model that:
1. uses a project-owned tokenizer (byte fallback and trainable byte-level BPE);
2. trains from randomly initialised weights on an approved local corpus;
3. predicts the next token and generates text;
4. saves and reloads local checkpoints with their exact tokenizer vocabulary;
5. runs inference locally without making network requests;
6. is evaluated on held-out data with documented metrics.

This is a research foundation, not a claim that a production chatbot already exists.

## Offline-first principles

- **Local inference by default:** no hosted AI API or hidden cloud fallback.
- **Local training:** once dependencies and data are available, training runs from local files.
- **Local knowledge:** approved documents and app data can be indexed on-device.
- **Optional connectivity:** sync and model updates are separate from core inference.
- **Honest boundaries:** offline models cannot know new events or remote account changes until synced.
- **Security:** never commit credentials, private user data or production database exports.

## Repository map

- `docs/` — architecture, roadmap, data policy and offline plan.
- `configs/` — reproducible model and training configuration.
- `necpra_ai/` — tokenizer, model, training and inference foundations.
- `tests/` — automated tests.
- `scripts/` — repeatable local developer commands.
- `data/` — local-only datasets; raw data is git-ignored.
- `checkpoints/` — local-only model checkpoints; git-ignored.
- `tokenizers/` — local tokenizer artifacts; do not commit generated vocabularies without an explicit release decision.

## Development setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

PyTorch is used for tensor operations and training; it is not an external AI service.

## Prepare and train a tokenizer

Prepare the approved corpus first:

```bash
python scripts/prepare_dataset.py --input-dir data/raw --output-dir data/processed
```

Train a project-owned byte-level BPE vocabulary from the training split:

```bash
python scripts/train_tokenizer.py --input-file data/processed/train.txt --vocab-size 512 --output tokenizers/necpra-bpe.json
```

The vocabulary starts with all 256 possible bytes, then learns frequent byte-pair merges from the supplied corpus. It can encode any UTF-8 input without an unknown-token fallback. The learned vocabulary is specific to its training corpus; retrain it when the corpus strategy changes, and keep it paired with the model checkpoint. This is a first implementation, not yet a claim of optimal multilingual segmentation.

## First local training run

Train from random weights using the matching tokenizer:

```bash
python scripts/train.py --text-file data/processed/train.txt --validation-file data/processed/validation.txt --tokenizer tokenizers/necpra-bpe.json --steps 500
```

If `--tokenizer` is omitted, the original byte tokenizer is used as a reproducible baseline. The checkpoint stores the BPE vocabulary when one is used, so generation and evaluation automatically reload the exact same tokenizer.

Keep the test split untouched for final evaluation:

```bash
python scripts/evaluate.py --checkpoint checkpoints/first-run.pt --test-file data/processed/test.txt
```

The evaluator reports token-weighted loss and perplexity. Perplexity is tokenizer-specific, so compare experiments using the same tokenizer and test data. These metrics do not prove that answers are correct or that the model can hold a conversation. Do not train or tune against the test split. Raw and processed datasets are git-ignored; never commit private or unlicensed material.

## Run a saved model offline

```bash
python scripts/generate.py --checkpoint checkpoints/first-run.pt --prompt "Habari, NECPRA"
```

This local inference command reads the checkpoint and runs on CPU or an available CUDA GPU. It does not call a hosted model.

Read [the offline-first plan](docs/OFFLINE_FIRST.md), [roadmap](docs/ROADMAP.md), [architecture](docs/ARCHITECTURE.md), and [Kenyan-language corpus plan](docs/KENYAN_CORPUS_PLAN.md). The repository includes a small [original Kenyan-language seed set](data/seed/README.md) for pipeline experiments only; it is not large enough to train a capable chatbot.

## Current status

**Early research foundation.** The transformer and local generation path are prototypes. The BPE tokenizer is now trainable and integrated, but no useful production-grade NECPRA model weights or Android-ready model are included yet.
