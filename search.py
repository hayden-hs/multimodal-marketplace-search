"""CLIP candidate generation followed by title and model-aware reranking."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from catalog import ARCHIVE, read_image, read_jsonl, words
from vision import ClipVision, topk

CANDIDATES = 100
MODIFIERS = {
    "plus",
    "pro",
    "max",
    "ultra",
    "prime",
    "neo",
    "mini",
    "lite",
    "ace",
    "edge",
    "xl",
    "se",
}
FAMILIES = {
    "iphone",
    "ipad",
    "pixel",
    "note",
    "redmi",
    "galaxy",
    "mi",
    "oneplus",
    "mate",
    "moto",
    "nexus",
    "zenfone",
    "honor",
    "vivo",
    "oppo",
    "nokia",
    "realme",
    "lumia",
}


def model_keys(tokens):
    """Recognize compact codes (J7), separated codes (J 7), and model suffixes."""
    keys = set()
    for i, word in enumerate(tokens):
        if not any(c.isdigit() for c in word):
            continue
        prev = tokens[i - 1] if i else ""
        if word.isdigit():
            if prev not in FAMILIES and not (prev.isalpha() and len(prev) == 1):
                continue
            code = prev + word
        elif any(c.isalpha() for c in word):
            code = word
        else:
            continue
        keys.add(code)
        for suffix in tokens[i + 1 : i + 3]:
            if suffix not in MODIFIERS:
                break
            code += ":" + suffix
            keys.add(code)
    return keys


def split_text(text, model=""):
    tokens = words(text)
    title = {w for w in tokens if len(w) > 1 and w.isalpha() and w not in MODIFIERS}
    codes = model_keys(tokens)
    if model:
        pieces = words(model)
        codes.update(model_keys(pieces))
        if len(pieces) > 1 and len("".join(pieces)) <= 24:
            codes.update(model_keys(["".join(pieces)]))
    return title, codes


def model_score(qkeys, keys):
    if not qkeys or not keys:
        return 0.0
    hits = len(qkeys & keys)
    if hits == 0:
        return -0.25
    # Extra manufacturer identifiers should not drown out a device match.
    # A shared base number without the requested generation suffix gets partial credit.
    conflict = any(":" in k and k.split(":")[0] in qkeys and k not in qkeys for k in keys)
    return hits / len(qkeys) - (0.25 if conflict else 0.0)


@dataclass
class Features:
    indexes: np.ndarray
    cosine: np.ndarray
    title: np.ndarray
    model: np.ndarray

    def order(self, title_weight=0.0, model_weight=0.0):
        s = self.cosine + title_weight * self.title + model_weight * self.model
        return np.argsort(-s, axis=1, kind="stable")


class Ranker:
    def __init__(self, gallery):
        # Product IDs and category labels never enter a score.
        self.fields = [split_text(r["title"], r.get("model", "")) for r in gallery]
        df = Counter(w for title, _ in self.fields for w in title)
        self.idf = {w: math.log((1 + len(gallery)) / (1 + n)) + 1 for w, n in df.items()}

    def features(self, hints, indexes, similarity):
        titles = np.zeros_like(similarity)
        models = np.zeros_like(similarity)
        for i, (hint, ix) in enumerate(zip(hints, indexes, strict=True)):
            qt, qm = split_text(hint)
            weights = {w: self.idf[w] for w in qt if w in self.idf}
            denom = sum(weights.values()) or 1.0
            for j, idx in enumerate(ix):
                title, codes = self.fields[idx]
                titles[i, j] = sum(v for w, v in weights.items() if w in title) / denom
                models[i, j] = model_score(qm, codes)
        return Features(indexes, similarity, titles, models)


def retrieve(data, split):
    gallery = read_jsonl(data / f"{split}-gallery.jsonl")
    queries = read_jsonl(data / f"{split}-queries.jsonl")
    g = np.load(data / f"{split}-gallery.npy", mmap_mode="r")
    q = np.load(data / f"{split}-queries.npy")
    if len(g) != len(gallery) or len(q) != len(queries):
        raise ValueError("Photos and metadata are out of alignment")
    ix, sim = topk(q, g, CANDIDATES)
    features = Ranker(gallery).features([r["hint"] for r in queries], ix, sim)
    return gallery, queries, features


def search(data, models, params, image, hint, device="cpu", split="test", limit=10):
    gallery = read_jsonl(data / f"{split}-gallery.jsonl")
    x = np.load(data / f"{split}-gallery.npy", mmap_mode="r")
    with image if isinstance(image, Image.Image) else Image.open(image) as im:
        v = ClipVision(models, device).encode([im])
    ix, sim = topk(v, x, CANDIDATES)
    scores = Ranker(gallery).features([hint], ix, sim)
    order = scores.order(**params)[0]
    return [
        {
            **gallery[ix[0, j]],
            "image_rank": int(j + 1),
            "cosine": float(sim[0, j]),
            "title_score": float(scores.title[0, j]),
            "model_score": float(scores.model[0, j]),
        }
        for j in order[:limit]
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--query", type=int, help="Use a one-based query from the local test split")
    p.add_argument(
        "--hint", help="Optional title or model number. Pass an empty string for image only."
    )
    p.add_argument("--limit", type=int, default=10, choices=range(1, CANDIDATES + 1))
    p.add_argument(
        "--params", type=Path, default=Path(__file__).with_name("results") / "params.json"
    )
    a = p.parse_args()
    if a.query is not None:
        queries = read_jsonl(a.data / "test-queries.jsonl")
        if not 1 <= a.query <= len(queries):
            p.error("Query number is outside the test split")
        item = queries[a.query - 1]
        with (a.data / ARCHIVE).open("rb") as stream:
            a.image = read_image(stream, item["offset"])
        if a.hint is None:
            a.hint = item["hint"]
    params = json.loads(a.params.read_text())
    for i, r in enumerate(
        search(a.data, a.models or a.data, params, a.image, a.hint or "", a.device, limit=a.limit),
        1,
    ):
        print(
            f"{i}. {r['title']}\n   {r['id']} · image rank {r['image_rank']} · "
            f"cosine {r['cosine']:.3f} · title {r['title_score']:.2f} · model {r['model_score']:.2f}"
        )
