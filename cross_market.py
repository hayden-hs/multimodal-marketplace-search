"""Secondary evaluation using genuine titles and main photos from a different country."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from catalog import (
    ARCHIVE,
    dump_jsonl,
    image_index,
    listings,
    pixel_hash,
    read_image,
    read_jsonl,
    stable_key,
    validate,
    words,
)
from evaluate import record, verify
from search import CANDIDATES, Ranker
from vision import ClipVision, topk


def prepare(data, models, device):
    gallery = read_jsonl(data / "test-gallery.jsonl")
    primary = read_jsonl(data / "test-queries.jsonl")
    dev = (read_jsonl(data / "dev-gallery.jsonl"), read_jsonl(data / "dev-queries.jsonl"))
    by_id = {r["id"]: r for r in gallery}
    excluded = {r["id"] for r in primary}
    used = {r["pixels"] for rows in [gallery, primary, *dev] for r in rows}
    locations = image_index(data)
    candidates = []
    for r in listings(data / "abo-listings.tar"):
        dest = by_id.get(r["id"])
        if (
            dest
            and r["market"] != dest["market"]
            and r["id"] not in excluded
            and r["main"] in locations
            and r["main"] != dest["main"]
            and r["title"]
            and words(r["title"]) != words(dest["title"])
            and r["id"].casefold() not in r["title"].casefold()
        ):
            candidates.append(r)
    queries = []
    with (data / ARCHIVE).open("rb") as f:
        for r in sorted(candidates, key=lambda r: stable_key(r["id"] + r["market"])):
            if r["id"] in excluded:
                continue
            off = locations[r["main"]]
            h = pixel_hash(read_image(f, off))
            if h in used:
                continue
            excluded.add(r["id"])
            used.add(h)
            queries.append(
                dict(
                    id=r["id"],
                    photo=r["main"],
                    market=r["market"],
                    hint=r["title"],
                    offset=off,
                    pixels=h,
                )
            )
        validate(dev, (gallery, primary + queries))
        print(f"{len(queries):,} additional products with a distinct listing in another market")
        enc = ClipVision(models, device)
        vectors = np.vstack(
            [
                enc.encode([read_image(f, r["offset"]) for r in queries[i : i + 32]])
                for i in range(0, len(queries), 32)
            ]
        )
    np.save(data / "cross-queries.npy", vectors)
    dump_jsonl(data / "cross-queries.jsonl", queries)


def run(data, out):
    params = json.loads((out / "params.json").read_text())
    gallery = read_jsonl(data / "test-gallery.jsonl")
    queries = read_jsonl(data / "cross-queries.jsonl")
    ix, sim = topk(
        np.load(data / "cross-queries.npy"),
        np.load(data / "test-gallery.npy", mmap_mode="r"),
        CANDIDATES,
    )
    features = Ranker(gallery).features([r["hint"] for r in queries], ix, sim)
    dst = out / "cross-market"
    dst.mkdir(exist_ok=True, parents=True)
    record(dst, gallery, queries, features, params)
    info = {
        "test": {"gallery": len(gallery), "queries": len(queries)},
        "design": "Second domain's genuine main photo and title. Disjoint query products from primary test. Same frozen weights.",
    }
    (dst / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    verify(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "test", "all"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--out", type=Path, default=Path("runs/reproduction"))
    a = p.parse_args()
    if a.action in ("prepare", "all"):
        prepare(a.data, a.models or a.data, a.device)
    if a.action in ("test", "all"):
        run(a.data, a.out)
