# NECPRA AI development roadmap

A milestone is complete only when its code, data, tests and evidence are complete. Previously implemented foundations are not to be rebuilt in later milestones.

## Completed software foundations
- [x] Repository, architecture, data governance and offline-first principles.
- [x] Decoder-only transformer, byte tokenizer and project-owned byte-level BPE.
- [x] Local dataset preparation with deterministic splits and manifest.
- [x] Local base-model training, checkpointing, generation and held-out next-token evaluation.
- [x] Reviewed conversational JSONL metadata validator.
- [x] Language-by-language tokenizer benchmark tooling.
- [x] Response-only single-turn and multi-turn supervised fine-tuning implementation.
- [x] Local task-level exact-match evaluation harness.
- [x] Offline BM25 retrieval over approved local TXT/Markdown content.
- [x] Explicitly confirmed local memory add/list/update/delete prototype.
- [x] Permission-checked local tool registry with confirmation gates.

## Remaining work — evidence and product readiness

### Data and reproducibility
- [ ] Create sufficiently large, rights-cleared, human-reviewed English, Kiswahili, Sheng and code-switch corpora.
- [ ] Establish an immutable, representative task evaluation set with human-scored semantic correctness.
- [ ] Run automated tests successfully and fix all failures.
- [ ] Train and evaluate a reproducible base checkpoint; record dataset, tokenizer and checkpoint hashes.
- [ ] Run tokenizer benchmarks on held-out language-balanced examples.

### Conversational capability
- [ ] Build labelled intent, paraphrase, correction, ambiguity and colloquial-language test suites.
- [ ] Measure semantic correctness, groundedness, uncertainty and refusal, not only exact string match.
- [ ] Benchmark lexical retrieval against real NECPRA help queries; add semantic retrieval only if it materially improves measured results.
- [ ] Integrate the memory prototype with encrypted Android storage and the app's privacy controls.
- [ ] Implement typed, schema-validated NECPRA app handlers with authoritative database reads, permission checks and confirmation for consequential actions.

### Kenyan speech
- [ ] Integrate and benchmark local/offline speech recognition and speech synthesis.
- [ ] Evaluate Kenyan accents, background noise, colloquial speech, repairs and code-switching.
- [ ] Confirm uncertain speech before financial or account-changing actions.

### NECPRA product integration
- [ ] Inspect the current NECPRA app repository and design a stable local AI interface.
- [ ] Integrate Duka, Wallet, Chama, Friends, Groups, Messenger, Status and Settings with trusted app data.
- [ ] Use deterministic local database queries and calculators for balances, stock, counts and transactions; never let the language model invent them.
- [ ] Package a compatible model runtime and assets for Android.
- [ ] Test airplane mode, restart, low storage, upgrades, latency, memory and battery on target devices.

### Release gate
- [ ] Automated tests pass on CI.
- [ ] Base and instruction checkpoints have reproducible evaluation reports.
- [ ] Human-reviewed task tests meet agreed accuracy thresholds across supported languages.
- [ ] No hidden cloud inference dependency; offline tests pass.
- [ ] Security, privacy, safety and app-action permission tests pass.
