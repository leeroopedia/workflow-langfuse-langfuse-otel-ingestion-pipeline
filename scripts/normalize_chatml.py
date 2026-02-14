#!/usr/bin/env python3
"""
Test ChatML Normalization

Reads a JSON file containing input/output data and normalizes it
through the ChatML adapter system.

Usage:
    python scripts/normalize_chatml.py --input data.json
    python scripts/normalize_chatml.py --input data.json --framework openai
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.normalizers import ChatMLNormalizer, normalize_input, normalize_output
from src.normalizers.adapters.base import NormalizerContext


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to JSON file containing data to normalize",
    )
    parser.add_argument(
        "--kind", "-k",
        choices=["input", "output", "both"],
        default="both",
        help="What to normalize: 'input', 'output', or 'both' (default: both)",
    )
    parser.add_argument(
        "--framework", "-f",
        default=None,
        help="Force a specific adapter (e.g., 'openai', 'langgraph', 'gemini')",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    with open(input_path) as f:
        data = json.load(f)

    ctx = NormalizerContext(framework=args.framework)

    print("=" * 60)
    print("ChatML Normalization")
    print("=" * 60)

    if args.kind in ("input", "both"):
        print("\n--- Input Normalization ---")
        result = normalize_input(data, ctx)
        print(f"  Success: {result.success}")
        if result.success:
            print(f"  Messages: {json.dumps(result.messages, indent=4, default=str)}")
        else:
            print(f"  Error: {result.error}")

    if args.kind in ("output", "both"):
        print("\n--- Output Normalization ---")
        result = normalize_output(data, ctx)
        print(f"  Success: {result.success}")
        if result.success:
            print(f"  Messages: {json.dumps(result.messages, indent=4, default=str)}")
        else:
            print(f"  Error: {result.error}")


if __name__ == "__main__":
    main()
