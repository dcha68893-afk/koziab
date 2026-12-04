# NECPRA Kenyan-language corpus plan

## Objective

Build a rights-cleared, documented corpus that helps NECPRA AI understand and generate English, Kiswahili, Sheng, and natural code-switching used in Kenya. Language coverage must include informal speech, spelling variation, short messages, longer explanations, questions, corrections, and conversational context.

The corpus is a project asset. It must be built from material we are authorised to use, not from private user data or indiscriminate scraping.

## Current baseline

- `data/seed/kenyan_conversation_seed.txt` contains original synthetic examples written for software development.
- The seed set is for pipeline smoke tests and early experiments only.
- It is not a sufficiently large or representative training corpus.
- Do not report it as evidence of Kenyan language fluency.

## Data sources to develop

1. **Original authored material:** explanations, dialogues, short stories, instructions, questions, paraphrases and corrections written specifically for NECPRA AI.
2. **Consented contributors:** adults who receive a clear explanation of purpose, use, storage, retention and withdrawal process, and explicitly agree to contribute.
3. **Openly licensed resources:** only after checking the exact licence, attribution requirements, commercial-use conditions, derivative-work conditions and whether model training is permitted.
4. **Public-domain material:** only after verifying public-domain status in the relevant jurisdictions and for the exact edition or recording.

A website being publicly viewable does not mean its content is free to train on. Do not bypass access controls or terms.

## Language and content balance

Track language labels as approximate annotations, not absolute truth:
- English
- Kiswahili
- Sheng
- English-Kiswahili mixed
- English-Sheng mixed
- Kiswahili-Sheng mixed
- Three-way mixed
- Other Kenyan languages (future phase, with qualified reviewers)

Include different communication intents:
- asking for information;
- giving instructions;
- requesting clarification;
- correcting a misunderstanding;
- confirming or refusing;
- explaining a process;
- describing time, quantity, location and money;
- expressing uncertainty, emotion or urgency;
- conversational openings and closings.

Do not force every example into formal grammar. Preserve natural language while documenting spelling and annotation decisions.

## Contributor consent and privacy

Before collecting contributions, prepare a plain-language consent notice and a withdrawal procedure. Do not collect names, phone numbers, exact addresses, account identifiers or unrelated personal stories unless strictly necessary and separately authorised. Use contributor codes rather than names in the corpus registry. Store consent records separately from text.

NECPRA production messages, private chats, contacts, Duka sales, Wallet records, Chama records and other account data are excluded by default. A future opt-in programme would need a separate privacy, legal and security review before any use.

## Required source registry

Every source collection must have a record containing:
- stable source ID;
- description and source owner;
- acquisition date;
- exact licence or consent basis and a copy/reference to evidence;
- permitted purposes, including model training and redistribution if applicable;
- languages and approximate document count;
- contributor/reviewer process where relevant;
- preprocessing and exclusion steps;
- source-file hashes;
- restrictions, expiry and withdrawal contact/process.

Do not add a source to training until its record is complete and approved.

## Quality review

For each batch:
1. Check that the source is authorised for model training.
2. Remove secrets and personal identifiers.
3. Detect exact and near duplicates.
4. Check language labels and code-switching with fluent reviewers.
5. Remove corrupted, spam, abusive or low-quality material where it does not serve a defined evaluation purpose.
6. Keep a record of edits and reviewer decisions.
7. Split by source/document or contributor group before training to reduce leakage.
8. Keep a separately curated evaluation set that is never used for training or tuning.

Avoid making the training corpus dominated by one contributor, one website, one region, one topic or one register.

## Initial development targets

These are planning targets, not claims about current dataset size:
- First review batch: 500 independently authored or rights-cleared examples.
- Pilot corpus: 5,000 examples with language and intent labels.
- Broader corpus: 25,000+ reviewed examples, with source diversity and held-out evaluation.
- Add audio only in a separate phase with speaker consent, transcription rights and voice-data safeguards.

Quality and rights matter more than hitting a document count. A smaller clean corpus is preferable to a large unauthorised one.

## Evaluation

Maintain a held-out set with:
- equivalent questions phrased in different ways;
- spelling variation and code-switching;
- short, incomplete and ambiguous messages;
- correction turns such as "I meant..." and "you misunderstood";
- factual questions with verifiable answers;
- cases where the correct response is to ask a clarification question or admit uncertainty.

Measure language identification, intent accuracy, response relevance, factuality, refusal/uncertainty behaviour and performance by language. Have fluent speakers review generated samples. Do not use training loss alone as proof of conversational ability.
