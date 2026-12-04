# NECPRA AI

**An independently developed, offline-first AI system by NECPRA.**

NECPRA AI is a long-term project to build and own a multilingual conversational intelligence system, beginning with a small language model trained from randomly initialised weights.

Our central product requirement is that **basic AI assistance must work without an internet connection**. The model, tokenizer, inference runtime and approved local knowledge should be available on the device. Internet may be used for optional updates or synchronisation, never as a hidden requirement for ordinary local inference.

## First milestone

Build a reproducible small decoder-only language model that:
1. uses a project-owned tokenizer baseline;
2. trains from randomly initialised weights on an approved local corpus;
3. predicts the next token and generates text;
4. saves and reloads local checkpoints;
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

## First local training run

Place an approved UTF-8 text corpus on your machine, then run:

```bash
python scripts/train.py --text-file data/processed/starter.txt --steps 500
```

The corpus must be large enough for the configured context window and must comply with [the data policy](docs/DATA_POLICY.md).

## Run a saved model offline

```bash
python scripts/generate.py --checkpoint checkpoints/first-run.pt --prompt "Habari, NECPRA"
```

This local inference command reads the checkpoint and runs on CPU or an available CUDA GPU. It does not call a hosted model.

Read [the offline-first plan](docs/OFFLINE_FIRST.md), [roadmap](docs/ROADMAP.md), and [architecture](docs/ARCHITECTURE.md).

## Current status

**Early research foundation.** The transformer and local generation path are prototypes. No trained NECPRA model weights or Android-ready model are included yet.
