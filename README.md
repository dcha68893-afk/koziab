# NECPRA AI

**An independently developed AI system by NECPRA.**

NECPRA AI is a long-term project to build and own a multilingual conversational intelligence system, beginning with a small language model trained from randomly initialised weights and growing through measured research milestones.

The project is designed around ownership: our datasets and data-processing pipeline, tokenizer, model architecture, training code, model weights, evaluation suite, inference runtime, memory and retrieval systems, and NECPRA integrations. We may use established open-source engineering tools, but the core model is intended to be trained by this project rather than relying on a hosted AI API at runtime.

## First milestone

Build a reproducible small decoder-only language model that:
1. learns a project-owned tokenizer;
2. trains from randomly initialised weights on a carefully curated starter corpus;
3. predicts the next token and can generate text;
4. saves and reloads checkpoints;
5. is evaluated on held-out data with documented metrics.

This is the foundation, not a claim that a chatbot or production assistant already exists.

## Development principles

- **Build and understand:** implement the core pipeline in small, testable stages.
- **Own the model:** distinguish training from scratch from fine-tuning or wrapping an existing model.
- **Data responsibility:** use lawful, licensed, consented data; remove secrets and personal data; document provenance.
- **Measure quality:** maintain held-out tests and compare every meaningful change.
- **Honest capability:** expose uncertainty and never present generated output as verified fact.
- **Offline direction:** design toward local inference, while measuring actual device and memory limits.
- **Security:** never commit credentials, private user data, or production database exports.

## Repository map

- `docs/` — architecture, roadmap, data policy, experiment records.
- `configs/` — reproducible model and training configuration.
- `necpra_ai/` — Python package: tokenizer, model, training, generation and evaluation.
- `tests/` — automated tests for core components.
- `scripts/` — repeatable developer commands.
- `data/` — local-only datasets; raw data is git-ignored.
- `checkpoints/` — local-only model checkpoints; git-ignored.

## Start here

Read [the project roadmap](docs/ROADMAP.md), [architecture](docs/ARCHITECTURE.md), and [data policy](docs/DATA_POLICY.md).

### Development setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

The first implementation uses PyTorch for tensor operations and model training. PyTorch is an engineering framework, not an external AI service.

## Current status

**Foundation setup.** The repository is being established. No trained NECPRA model weights or production conversational assistant are included yet.
