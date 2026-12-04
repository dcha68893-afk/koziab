# Kenyan-language starter corpus

## What this is

`kenyan_conversation_seed.txt` is an original, human-readable starter set written for this repository. It contains short illustrative examples in English, Kiswahili, Sheng, and mixed Kenyan speech. It is not scraped from conversations, books, websites, or NECPRA users. No real person's private messages are included.

The examples are synthetic and authored for development. They are useful for exercising the local data pipeline and checking that the UTF-8 byte tokenizer preserves these writing styles. They are **not** a representative sample of Kenyan language use, a verified dictionary, or enough data to train a useful general chatbot.

## Use it

Copy the file into the raw-data folder, then run the preparation script:

```bash
# Linux/macOS
mkdir -p data/raw
cp data/seed/kenyan_conversation_seed.txt data/raw/
python scripts/prepare_dataset.py

# Windows PowerShell
New-Item -ItemType Directory -Force data/raw
Copy-Item data/seed/kenyan_conversation_seed.txt data/raw/
python scripts/prepare_dataset.py
```

The script creates local-only train, validation, test and manifest files under `data/processed/`. Keep the test split out of training.

## Before using for model training

- Review the examples for language quality and unintended ambiguity.
- Ask fluent Kenyan English, Kiswahili and Sheng speakers to review them.
- Add more independently authored material across regions, ages, contexts and writing styles, with documented permission.
- Keep a source and licence record for every added collection.
- Do not add private messages, phone contacts, financial details, account records or personal identifiers.
- Do not claim that this small seed corpus makes the model fluent or culturally representative.
