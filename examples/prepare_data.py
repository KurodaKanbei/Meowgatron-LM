"""Preprocess .parquet or .jsonl text corpora into MMIDIDX .bin/.idx files."""

import argparse
import time
from pathlib import Path

from core.data import prepare_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input .parquet/.jsonl file(s) or directory",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to HuggingFace tokenizer.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output prefix (writes <output>.bin, <output>.idx, <output>.json)",
    )
    parser.add_argument(
        "--text-field",
        default="text",
        help="Parquet column name or JSONL key containing text (default: text)",
    )
    parser.add_argument(
        "--eos-token",
        default="<|endoftext|>",
        help="EOS token appended after each document (default: <|endoftext|>)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes for parallel tokenization",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    metadata = prepare_dataset(
        args.input,
        args.tokenizer,
        args.output,
        text_field=args.text_field,
        eos_token=args.eos_token,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - started
    rate = metadata["num_tokens"] / elapsed if elapsed > 0 else 0.0
    print(
        f"Prepared {metadata['num_docs']:,} docs, {metadata['num_tokens']:,} tokens "
        f"({metadata['dtype']}) in {elapsed:.1f}s ({rate / 1e6:.2f}M tok/s) -> {args.output}"
    )


if __name__ == "__main__":
    main()
