"""Inspect saved ranks in the 100,000-item gallery, without an ML runtime."""

import argparse
import csv
from pathlib import Path


def label(rank):
    return f"#{rank}" if rank else "outside the top 100"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query", type=int, help="One-based row in the saved rankings")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    p.add_argument("--outcome", choices=["gained", "lost", "hit", "miss"])
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()
    shown = 0
    with (args.out / "ranks.csv").open() as f:
        for index, r in enumerate(csv.DictReader(f), 1):
            if args.query is not None and index != args.query:
                continue
            a, b, c = [int(r[k]) for k in ("image", "with_title", "reranked")]
            x, y = (0 < a <= 10), (0 < c <= 10)
            outcome = {
                (False, True): "gained",
                (True, False): "lost",
                (False, False): "miss",
                (True, True): "hit",
            }[x, y]
            if args.outcome and outcome != args.outcome:
                continue
            shown += 1
            print(f"Query {index}   {outcome}")
            print(f"    Image {label(a)}, with title {label(b)}, with model {label(c)}")
            if shown >= args.limit:
                break
    if not shown:
        p.error("No matching product")


if __name__ == "__main__":
    main()
