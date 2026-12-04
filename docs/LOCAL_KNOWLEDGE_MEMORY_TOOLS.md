# Local knowledge, memory and application tools

This layer is separate from the language model. Exact account values and application state must come from trusted local app data, never from generated text.

## Local knowledge retrieval

LocalKnowledgeIndex builds a deterministic BM25 lexical index from approved local TXT and Markdown files. It does not call an embedding API or the internet. Search results include their source path. build_grounded_prompt instructs the model to use retrieved context and admit when local sources do not contain the answer.

This is a lexical baseline, not semantic vector search. It must be benchmarked on real help questions before being treated as reliable.

## User-controlled memory

LocalMemoryStore provides add, list, update and delete operations. Every mutation requires explicit user confirmation. Do not silently extract or save user facts. The SQLite implementation is a development baseline for non-sensitive preferences; production Android integration must use the app's encrypted private storage and established privacy controls. Never put credentials, payment secrets or sensitive records in this store.

## Permission-checked tools

LocalToolRegistry executes only handlers registered by the application. Each tool declares a permission, and consequential actions can require explicit confirmation. This registry does not interpret natural language and does not expose arbitrary SQL or shell execution.

For NECPRA integration, app-owned handlers must read authoritative local state, validate all arguments, enforce the signed-in user's access rights, and return structured results. Financial actions, payments, stock changes and messages must require the appropriate confirmation and idempotency protections.
