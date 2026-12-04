"""Prepare approved local text into deterministic train/validation/test splits."""
from __future__ import annotations

import argparse
from pathlib import Path

from necpra_ai.data import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and split approved UTF-8 text files without network access"
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--min-characters", type=int, default=20)
    args = parser.parse_args()

    try:
        report = prepare_dataset(
            args.input_dir,
            args.output_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            min_characters=args.min_characters,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("Dataset prepared locally.")
    for key, value in report.__dict__.items():
        print(f"{key}={value}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
