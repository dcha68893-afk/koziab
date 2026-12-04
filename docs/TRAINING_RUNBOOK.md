# NECPRA AI training runbook

This runbook makes a first experiment reproducible. It does not prescribe scaling
before data quality and baseline results justify it.

## 1. Prepare the environment

Use Python 3.11+, install the project and development dependencies, and run
`python -m pytest -q`. Record Python, PyTorch, operating system and device details.

## 2. Prepare lawful data

- Place approved plain-text source documents under `data/raw/`.
- Record source, licence/consent, language and reviewer in the source registry.
- Keep personal or confidential data out.
- Prepare deterministic document-level splits:

```bash
python scripts/prepare_dataset.py --input-dir data/raw --output-dir data/processed
```

Inspect the manifest and document counts. A tiny corpus is only a pipeline smoke test.

## 3. Train and benchmark the tokenizer

Train only on the training split:

```bash
python scripts/train_tokenizer.py --input-file data/processed/train.txt --vocab-size 512 --output tokenizers/necpra-bpe.json
```

Create a language-labelled held-out JSONL file and run:

```bash
python scripts/benchmark_tokenizer.py --tokenizer tokenizers/necpra-bpe.json --test-file data/evaluation/tokenizer-heldout.jsonl --output reports/tokenizer-benchmark.json
```

Compare each language separately. Do not select a tokenizer from one aggregate score if it fragments Kiswahili or Sheng disproportionately.

## 4. Train a baseline from random initialisation

```bash
python scripts/train.py --text-file data/processed/train.txt --validation-file data/processed/validation.txt --tokenizer tokenizers/necpra-bpe.json --steps 500 --output checkpoints/baseline.pt
```

Record the seed, config, data manifest hash, tokenizer hash, steps, device, elapsed time,
validation loss and checkpoint hash. The current trainer is a small prototype; do not
assume 500 steps or the default model size is sufficient.

## 5. Evaluate once on untouched test data

```bash
python scripts/evaluate.py --checkpoint checkpoints/baseline.pt --test-file data/processed/test.txt
```

Perplexity is tokenizer-specific and measures next-token prediction, not whether an
assistant gives correct answers. Also maintain a human-reviewed question set measuring
intent recognition, paraphrase handling, language switching, factuality, refusal,
multi-turn continuity and task completion before calling the model useful.

## 6. Promote only with evidence

Keep experiment artefacts local and version metadata, not private corpus contents.
Never replace a known-good checkpoint without a reproducible evaluation report.
A model is not ready for Android deployment until it has been profiled on target
phones for memory, latency, storage, thermal behaviour and airplane-mode operation.
