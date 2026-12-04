# NECPRA AI development roadmap

Every milestone needs working code, tests, data provenance and evaluation evidence.

## Milestone 0 — Foundation
- Establish repository, environment, architecture and data rules.
- Add a small transformer, tokenizer, local training and local generation.
- Verify the core pipeline with automated tests.

## Milestone 1 — First model trained from random weights
- Prepare a lawful, documented starter corpus.
- Train the byte-token baseline from random initialisation.
- Save a checkpoint and generate text locally.
- Record validation loss, tokens processed, compute and limitations.

## Milestone 2 — Data and tokenizer quality
- Build corpus ingestion, normalisation, deduplication and filtering.
- Expand English, Kiswahili and Kenyan code-switching coverage.
- Develop and evaluate a learned subword tokenizer.
- Track source, licence, consent, language and filtering decisions.

## Milestone 3 — Stronger language model
- Scale only when data and compute justify it.
- Improve training stability, checkpoint recovery and experiment tracking.
- Evaluate on held-out, domain-balanced tests.
- Develop carefully curated instruction data.

## Milestone 4 — Conversational intelligence
- Train instruction-following behaviour using project-curated examples.
- Add dialogue context and turn management.
- Evaluate instruction adherence, factuality, uncertainty and refusal behaviour.

## Milestone 5 — Knowledge, memory and reasoning
- Add a versioned local knowledge store and on-device retrieval.
- Add user-controlled memory with inspection and deletion.
- Build verified tool interfaces for app actions.
- Evaluate arithmetic, structured reasoning and task completion.

## Milestone 6 — Kenyan language and voice
- Support English, Kiswahili, Sheng and natural code-switching.
- Evaluate speech recognition and speech generation as separate components.
- Test accents, noisy audio, grammar variation and paraphrases.
- Require confidence checks before interpreting consequential voice commands.

## Milestone 7 — Offline NECPRA deployment
- Integrate Duka, Wallet, Chama, Friends, Groups, Messenger, Status and Settings through authenticated local interfaces.
- Profile memory, model size, latency and tokens/second on target Android devices.
- Evaluate quantisation and a mobile inference runtime.
- Package model assets for offline use and test airplane mode, restart and low-storage conditions.
- Keep updates and sync optional; preserve the last known-good local model.

## Milestone 8 — Research and releases
- Maintain regression datasets and release gates.
- Version data, tokenizer, model, configuration and evaluation reports together.
- Monitor quality, latency, memory and safety.
- Reproduce releases before replacing them.

## Immediate next work
1. Install Python and PyTorch in the development environment.
2. Run the automated tests.
3. Prepare a small approved local corpus with documented rights and language coverage.
4. Run a tiny CPU training experiment.
5. Generate text from the saved checkpoint with networking disabled.
6. Record the baseline before increasing model size.
