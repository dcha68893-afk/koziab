"""Evaluate a checkpoint against human-reviewed prompt/reference-answer JSONL."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from necpra_ai.config import ModelConfig
from necpra_ai.model import LanguageModel
from necpra_ai.tokenizer import ByteBPETokenizer, ByteTokenizer


def normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local task-level answer evaluation")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--test-file", required=True, type=Path,
                        help="JSONL with prompt and expected_response fields")
    parser.add_argument("--new-tokens", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("reports/task-evaluation.json"))
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.test_file.is_file():
        parser.error("checkpoint and test file must exist")
    if args.new_tokens < 1:
        parser.error("--new-tokens must be positive")
    try:
        rows = [json.loads(line) for line in args.test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or any(not isinstance(row, dict) or not isinstance(row.get("prompt"), str)
                           or not isinstance(row.get("expected_response"), str) for row in rows):
            raise ValueError("test rows must contain prompt and expected_response strings")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        tokenizer = (
            ByteBPETokenizer.from_dict(checkpoint["tokenizer_state"])
            if checkpoint.get("tokenizer") == "byte-bpe-v1"
            else ByteTokenizer()
        )
        model = LanguageModel(config)
        model.load_state_dict(checkpoint["model_state"])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(f"invalid evaluation inputs: {exc}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    results = []
    for row in rows:
        prompt_ids = tokenizer.encode("User: " + row["prompt"] + "\nAssistant: ")
        prompt_ids = prompt_ids[-config.block_size:]
        with torch.no_grad():
            generated = model.generate(
                torch.tensor([prompt_ids], dtype=torch.long, device=device),
                max_new_tokens=args.new_tokens, temperature=0.7, top_k=40,
            )[0].tolist()
        answer = tokenizer.decode(generated[len(prompt_ids):]).strip()
        expected = row["expected_response"]
        results.append({
            "prompt": row["prompt"],
            "expected_response": expected,
            "generated_response": answer,
            "normalised_exact_match": normalise(answer) == normalise(expected),
        })
    score = sum(item["normalised_exact_match"] for item in results)
    report = {
        "examples": len(results),
        "normalised_exact_matches": score,
        "normalised_exact_match_rate": round(score / len(results), 4),
        "warning": "Exact match is a narrow metric; human review is required for semantic correctness.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"examples={len(results)}")
    print(f"normalised_exact_match_rate={report['normalised_exact_match_rate']:.4f}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
