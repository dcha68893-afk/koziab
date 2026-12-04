"""Train NECPRA's byte-level BPE vocabulary from approved local text."""
from __future__ import annotations

import argparse
from pathlib import Path

from necpra_ai.tokenizer import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a local NECPRA BPE tokenizer")
    parser.add_argument("--input-file", required=True, type=Path,
                        help="UTF-8 corpus; documents may be separated by blank lines")
    parser.add_argument("--output", type=Path, default=Path("tokenizers/necpra-bpe.json"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if not args.input_file.is_file():
        parser.error(f"input file not found: {args.input_file}")
    if args.vocab_size < 256 or args.min_frequency < 2:
        parser.error("--vocab-size must be >=256 and --min-frequency must be >=2")
    text = args.input_file.read_text(encoding="utf-8")
    documents = [part for part in text.split("\n\n") if part.strip()]
    try:
        tokenizer = ByteBPETokenizer.train(documents, args.vocab_size, args.min_frequency)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output)
    print(f"documents={len(documents)}")
    print(f"vocab_size={tokenizer.vocab_size}")
    print(f"merges_learned={len(tokenizer.merges)}")
    print(f"saved_tokenizer={args.output}")


if __name__ == "__main__":
    main()
