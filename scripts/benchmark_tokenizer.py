"""Compare byte and BPE tokenisation on a language-labelled held-out JSONL set."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def benchmark(path: Path, tokenizer: ByteBPETokenizer) -> dict:
    totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"examples": 0, "utf8_bytes": 0, "byte_tokens": 0, "bpe_tokens": 0}
    )
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get("language"), str) or not isinstance(row.get("text"), str):
                raise ValueError(f"line {line_number}: expected language and text strings")
            language, sample = row["language"], row["text"]
            if not sample:
                raise ValueError(f"line {line_number}: text must not be empty")
            byte_ids = ByteTokenizer().encode(sample)
            bpe_ids = tokenizer.encode(sample)
            if tokenizer.decode(bpe_ids) != sample:
                raise ValueError(f"line {line_number}: BPE round-trip failed")
            item = totals[language]
            item["examples"] += 1
            item["utf8_bytes"] += len(sample.encode("utf-8"))
            item["byte_tokens"] += len(byte_ids)
            item["bpe_tokens"] += len(bpe_ids)
    if not totals:
        raise ValueError("benchmark file contains no examples")
    report = {}
    for language, values in sorted(totals.items()):
        report[language] = {
            **values,
            "bpe_tokens_per_byte": round(values["bpe_tokens"] / values["utf8_bytes"], 4),
            "byte_to_bpe_reduction_percent": round(
                100 * (1 - values["bpe_tokens"] / values["byte_tokens"]), 2
            ),
        }
    return {"languages": report, "total_examples": sum(x["examples"] for x in totals.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NECPRA byte/BPE tokenisation")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--test-file", required=True, type=Path,
                        help="Held-out JSONL rows: {\"language\": \"sw\", \"text\": \"...\"}")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.tokenizer.is_file() or not args.test_file.is_file():
        parser.error("tokenizer and test files must exist")
    try:
        result = benchmark(args.test_file, ByteBPETokenizer.load(args.tokenizer))
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
