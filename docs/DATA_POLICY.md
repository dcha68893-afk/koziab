# Dataset governance and handling policy

Training data quality and rights are foundational engineering requirements.

## Allowed source categories
- Text written by the project specifically for training.
- Public-domain material whose status has been checked for the relevant jurisdiction.
- Material under a licence that permits the intended use, including model training where required.
- Contributions from people who have given informed, documented permission for the stated purpose.

## Do not ingest
- Private chats, contact lists, financial records, identity documents or production database exports.
- Passwords, API keys, access tokens, private keys or other secrets.
- Scraped content where the rights or terms do not permit the intended use.
- Personal information without a documented lawful basis and appropriate consent or other authorisation.

## Required dataset record
For each source, record:
- source name and origin;
- owner or publisher;
- licence, permission or public-domain basis;
- date acquired and responsible maintainer;
- languages and approximate volume;
- preprocessing, filtering and deduplication steps;
- known limitations and any expiry or removal conditions.

## Processing rules
1. Keep raw source files outside Git by default.
2. Scan for secrets and personal information before processing.
3. Remove duplicates and boilerplate.
4. Preserve language variety; do not silently discard Kiswahili or code-switching.
5. Create train/validation/test splits before model training.
6. Keep evaluation examples out of training data.
7. Record dataset versions and hashes for reproducibility.
8. Honour valid deletion or licence-removal requests and document affected dataset versions.

## User feedback
NECPRA user conversations must not become training data merely because they exist. Any future feedback programme must explain what is collected, why, retention, access, opt-out and deletion, and obtain the necessary permission.

This document is an engineering policy, not a substitute for jurisdiction-specific legal review.
