#!/usr/bin/env python3
"""Register a protected evaluation set (e.g. the 20-question Qwen2.5-7B baseline).

    python scripts/register_holdout.py /path/to/baseline_questions.json --name qwen25_7b_baseline

* Copies the file byte-for-byte to data/holdout/<name>/ and records its SHA-256.
  The original file is never modified.
* Fingerprints every question. Training-data preparation and router development
  then refuse any question that matches (exactly, or token-Jaccard >= 0.6).
* Benchmark runs on the hold-out verify the checksum first.
Accepted formats: .json (list, or {"questions": [...]}), .jsonl, .csv, .txt (one per line).
Question field names are auto-detected (question/prompt/q/query/input).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import resolve_path  # noqa: E402
from medipredict.thinking.questions import register_holdout  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--name", default="qwen25_7b_baseline")
    ap.add_argument("--expect", type=int, default=20, help="expected number of questions (0 = don't check)")
    args = ap.parse_args(argv)
    m = register_holdout(args.source, resolve_path(f"data/holdout/{args.name}"), args.name)
    print(f"Registered {m['n_questions']} questions as '{args.name}' (sha256 {m['sha256'][:16]}...)")
    print(f"Manifest: data/holdout/{args.name}/manifest.json")
    if args.expect and m["n_questions"] != args.expect:
        print(f"WARNING: expected {args.expect} questions, found {m['n_questions']}. Check the file.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
