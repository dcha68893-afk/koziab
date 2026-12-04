# NECPRA AI development roadmap

Every milestone needs working code, tests, data provenance and evaluation evidence. A checked-in script is not the same as a completed experiment.

## Milestone 0 — Foundation
- [x] Establish repository, environment, architecture and data rules.
- [x] Add a small transformer, byte tokenizer, local training and local generation.
- [x] Add automated test workflow (execution status must be checked on GitHub).

## Milestone 1 — Reproducible first model
- [x] Add local training, checkpoint saving, generation and held-out next-token evaluation scripts.
- [ ] Run tests successfully on CI and a local development machine.
- [ ] Prepare a sufficiently large, rights-cleared corpus.
- [ ] Train from random initialisation and save a reproducible baseline checkpoint.
- [ ] Record hardware, runtime, tokens processed, train/validation curves and checkpoint hash.

## Milestone 2 — Data and tokenizer quality
- [x] Add deterministic local text preparation, deduplication and source-file hashes.
- [x] Add byte-level BPE with complete byte fallback.
- [x] Add reviewed conversational JSONL schema and strict metadata validation.
- [x] Add language-by-language BPE benchmark against the byte baseline.
- [ ] Populate balanced, reviewed English, Kiswahili, Sheng and code-switching corpora.
- [ ] Measure token fragmentation on genuinely held-out samples and choose vocabulary based on evidence.

## Milestone 3 — Stronger language model
- [ ] Establish a baseline, then tune model size, context length, optimiser and training schedule against available compute.
- [ ] Add checkpoint resume, best-validation checkpoint selection and experiment tracking.
- [ ] Add data-manifest and tokenizer hashes to every training run.
- [ ] Evaluate overfitting and language/domain imbalance before scaling.
- [ ] Develop a dedicated instruction/dialogue training objective; the current trainer is next-token only.

## Milestone 4 — Conversational intelligence
- [ ] Build reviewed multi-turn instruction data with paraphrases, spelling variation, corrections and code-switching.
- [ ] Train and evaluate instruction following separately from base language modelling.
- [ ] Add explicit dialogue context handling and safe turn truncation.
- [ ] Evaluate intent accuracy, semantic equivalence, ambiguity handling, factuality, uncertainty and refusal.
- [ ] Compare paraphrases and noisy/colloquial utterances against human-labelled expected intents and answers.

## Milestone 5 — Knowledge, memory and reasoning
- [ ] Add local retrieval over approved NECPRA help content and user-authorised app data.
- [ ] Add user-controlled memory with inspection, correction and deletion.
- [ ] Build typed, permission-checked tools for app actions; require confirmation for consequential actions.
- [ ] Use deterministic calculators and database queries for exact values instead of asking the language model to guess.
- [ ] Evaluate retrieval grounding, arithmetic, task completion and stale/offline data behaviour.

## Milestone 6 — Kenyan language and voice
- [ ] Expand English, Kiswahili, Sheng and natural code-switching coverage.
- [ ] Evaluate speech recognition and speech generation as separate components.
- [ ] Test Kenyan accents, noisy audio, grammar variation, speech repairs and paraphrases.
- [ ] Require confidence checks and user confirmation before consequential voice commands.

## Milestone 7 — Offline NECPRA deployment
- [ ] Integrate Duka, Wallet, Chama, Friends, Groups, Messenger, Status and Settings through authenticated local interfaces.
- [ ] Profile memory, model size, latency and tokens/second on target Android devices.
- [ ] Evaluate quantisation and a mobile inference runtime.
- [ ] Package model assets for offline use and test airplane mode, restart and low-storage conditions.
- [ ] Keep updates and sync optional; preserve the last known-good local model.

## Milestone 8 — Research and releases
- [ ] Maintain regression datasets and release gates.
- [ ] Version data, tokenizer, model, configuration and evaluation reports together.
- [ ] Monitor answer quality, latency, memory and safety.
- [ ] Reproduce releases before replacing them.

## Current next actions

1. Verify the automated workflow and fix any failing tests.
2. Collect and review lawful conversational and language-model data.
3. Run tokenizer benchmarks on held-out language-balanced data.
4. Run a small training experiment and preserve its evaluation report.
5. Only then decide whether to improve the model, expand data, or move to instruction training.
