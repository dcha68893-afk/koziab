"""Check that a JSONL conversation corpus is reviewed and rights-cleared."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from necpra_ai.corpus import validate_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate NECPRA conversational JSONL data")
    parser.add_argument("--input-file", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="Optional path for a JSON validation report")
    args = parser.parse_args()
    if not args.input_file.is_file():
        parser.error(f"input file not found: {args.input_file}")
    try:
        report = validate_jsonl(args.input_file)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        parser.error(str(exc))
    report["source_file"] = args.input_file.name
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
