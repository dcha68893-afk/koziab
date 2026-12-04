# Initial technical architecture

## Design goal
Build a project-owned autoregressive language model and progressively add the systems required for a reliable conversational assistant. The initial implementation is intentionally small enough to inspect and test.

## Initial flow

```text
Approved text corpus
      |
      v
Data validation and split
      |
      v
Byte tokenizer (baseline)
      |
      v
Token sequences -> next-token batches
      |
      v
Decoder-only causal transformer
      |
      +----> training loss / validation loss
      |
      v
Checkpoint (weights + model configuration)
      |
      v
Autoregressive text generation
```

## Core boundaries

- **Data layer:** accepts only approved text sources and records provenance outside model code.
- **Tokenizer:** maps UTF-8 bytes to token IDs. IDs 0–255 represent byte values; this baseline is lossless but not compact.
- **Model:** predicts the next token using causal self-attention. Future tokens must never influence earlier positions.
- **Training:** optimises cross-entropy on shifted token sequences and evaluates on held-out text.
- **Checkpointing:** stores model weights and configuration so a run can be resumed or reproduced.
- **Evaluation:** keeps validation separate from training and reports measurable results.

## Model ownership
The initial transformer weights are randomly initialised. PyTorch supplies tensor operations and automatic differentiation; it does not provide the model weights or an AI API. The project owns its model implementation, configuration and resulting checkpoints.

## Planned components
Later modules may include a learned subword tokenizer, corpus pipeline, instruction tuning, retrieval, memory, speech, tool routing, safety checks and mobile inference. They should remain separate modules with explicit interfaces.

## Non-goals of the first milestone
- No claim of human-level reasoning or broad factual knowledge.
- No use of a hosted AI API as a hidden fallback.
- No production user data in the training corpus.
- No automatic NECPRA money movement or account changes from model output.
