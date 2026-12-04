# NECPRA AI development roadmap

This roadmap is milestone-driven. Each stage must have working code, tests, documented data provenance and an evaluation result before the next stage is treated as complete.

## Milestone 0 — Project foundation
- Establish repository structure, development environment and engineering standards.
- Define model ownership, data governance and evaluation principles.
- Add a minimal, testable language-model implementation.

**Exit evidence:** tests pass; setup is reproducible; architecture and data rules are documented.

## Milestone 1 — First model trained from random weights
- Implement and test a tokenizer. The starter byte tokenizer is a transparent baseline, not the final multilingual tokenizer.
- Build a decoder-only transformer with causal self-attention.
- Prepare a small, legally usable text corpus with provenance records.
- Split training and validation data before training.
- Train from random initialisation using next-token prediction.
- Save checkpoints and generate sample text.
- Record training loss, validation loss, tokens processed, compute used and known limitations.

**Exit evidence:** a reproducible run produces model weights from random initialisation and a held-out evaluation report.

## Milestone 2 — Data and tokenizer quality
- Build corpus ingestion, normalisation, deduplication and quality checks.
- Expand English, Kiswahili and Kenyan code-switching coverage.
- Evaluate a learned subword tokenizer against the byte baseline.
- Track source, licence, consent, language and filtering decisions for every dataset.

## Milestone 3 — Language modelling capability
- Scale model size only when compute and data justify it.
- Improve training stability, batching, checkpoint recovery and experiment tracking.
- Evaluate perplexity and generation on held-out, domain-balanced samples.
- Build careful prompt/completion and instruction datasets.

## Milestone 4 — Conversational assistant
- Train instruction-following behaviour using project-curated examples.
- Add dialogue formatting, conversation context and turn management.
- Measure instruction adherence, factuality, refusal quality and uncertainty.
- Keep retrieval-backed factual answers distinguishable from model-generated text.

## Milestone 5 — Knowledge, memory and reasoning
- Add a searchable, versioned knowledge store for approved NECPRA documentation.
- Add user-controlled memory with consent, inspection and deletion workflows.
- Build tool-use contracts with authentication, permission checks and action confirmation.
- Evaluate arithmetic, structured reasoning and task completion with verifiable tests.

## Milestone 6 — Speech and Kenyan language support
- Evaluate speech recognition and speech generation as separate components.
- Support English, Kiswahili, Sheng and natural code-switching.
- Test noisy audio, accents, grammar variation, paraphrases and ambiguous requests.
- Never execute a consequential action solely on a low-confidence transcription.

## Milestone 7 — NECPRA integration and offline deployment
- Integrate Duka, Wallet, Chama, Friends, Groups, Messenger, Status and Settings through narrow, authenticated tools.
- Separate model suggestions from trusted application data and action execution.
- Optimise inference through profiling, quantisation and device-specific testing.
- Provide graceful offline behaviour and clear boundaries when local knowledge is unavailable.

## Milestone 8 — Continuous research and release
- Maintain regression datasets and release gates.
- Version datasets, tokenizer, model configuration, weights and evaluation reports together.
- Monitor quality, latency, memory, safety and user feedback.
- Reproduce previous releases before replacing them.

## Immediate next work
1. Set up Python and PyTorch on the development machine.
2. Run the test suite.
3. Create a small, clean starter text corpus with documented rights and language coverage.
4. Run a tiny CPU training experiment to verify the complete pipeline.
5. Record the baseline before increasing model size or collecting more data.
