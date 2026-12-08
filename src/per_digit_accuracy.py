"""Print per-digit accuracy from a run_single_mlp results.json."""
import argparse
import json
from pathlib import Path

import numpy as np


def print_per_digit(results, key):
    report = results.get(key)
    if report is None:
        print(f"\nNo {key} results found.")
        return

    matrix = np.asarray(report["confusion_matrix"])
    totals = matrix.sum(axis=1)
    correct = matrix.diagonal()

    print(f"\n{key.replace('_', ' ').title()}")
    print(f"{'Digit':>5} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")

    for digit, (hits, total) in enumerate(zip(correct, totals)):
        accuracy = f"{hits / total:.2%}" if total else "N/A"
        print(
            f"{digit:>5} {int(hits):>8} "
            f"{int(total):>8} {accuracy:>10}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--split",
        choices=["official_test", "additional_test", "both"],
        default="both",
    )
    args = parser.parse_args()

    results = json.loads(args.file.read_text())

    splits = (
        ["official_test", "additional_test"]
        if args.split == "both"
        else [args.split]
    )

    for split in splits:
        print_per_digit(results, split)