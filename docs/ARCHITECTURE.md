# Initial technical architecture

## Design goal
Build a project-owned autoregressive language model with local-first inference. The first implementation is deliberately small and inspectable.

## Initial flow

```text
Approved local corpus
       |
       v
Validation and train/validation split
       |
       v
UTF-8 byte tokenizer (baseline)
       |
       v
Next-token training batches
       |
       v
Decoder-only causal transformer
       |
       +----> training and validation metrics
       |
       v
Local checkpoint (weights + config)
       |
       v
Offline inference on CPU / supported GPU
```

## Core boundaries

- **Data:** approved sources with recorded provenance; raw files stay local.
- **Tokenizer:** maps UTF-8 bytes to IDs 0–255. This is lossless but not compact or an ideal final multilingual tokenizer.
- **Model:** causal self-attention prevents future tokens influencing earlier positions.
- **Training:** next-token cross-entropy on local data with a held-out validation split.
- **Checkpoint:** model weights and configuration are saved locally.
- **Inference:** loads the checkpoint and generates locally; it has no network client.
- **Application data:** balances, stock and messages come from trusted local application storage, never model guesses.

## Offline capability boundary
A local model can use learned knowledge and local files. It cannot know new events or remote account changes without a sync. Optional sync and updates must not be prerequisites for basic local generation.

## Model ownership
Weights start from random initialisation. PyTorch provides tensor operations and automatic differentiation, not pretrained weights or a hosted AI service. The project owns its model code, configuration and trained checkpoints.

## Non-goals of the first milestone
- No claim of human-level reasoning or broad factual knowledge.
- No hosted AI API fallback.
- No production user data in the training corpus.
- No autonomous financial or account-changing actions from generated text.
