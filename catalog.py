"""Construct two product-disjoint multi-view search tasks from Amazon Berkeley Objects."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

SEED = "abo-cross-view-17"
ARCHIVE = "abo-images-small.tar"


def stable_key(s):
    return hashlib.sha256(f"{SEED}/{s}".encode()).digest()


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def value(row, name):
    values = row.get(name) or []
    return str(values[0].get("value", "")).strip() if values else ""


def hint(row):
    """A short structured query without access to item_name, model_number or ASIN."""
    fields = [value(row, k) for k in ("brand", "model_name", "color", "product_type")]
    tokens = []
    for field in fields:
        for token in words(field):
            if token not in tokens:
                tokens.append(token)
    return " ".join(tokens[:12])


def image_index(data):
    """Index the uncompressed tar in place. No extraction of external paths."""
    path = data / "offsets.json"
    if path.exists():
        return json.loads(path.read_text())
    with gzip.open(data / "images.csv.gz", "rt") as f:
        by_path = {"images/small/" + r["path"]: r["image_id"] for r in csv.DictReader(f)}
    offsets = {}
    with tarfile.open(data / ARCHIVE, "r:") as t:
        for member in t:
            key = by_path.get(member.name)
            if key and member.isfile():
                offsets[key] = [member.offset_data, member.size]
            t.members.clear()
    if len(offsets) != len(by_path):
        raise ValueError(f"Image map incomplete: {len(offsets)} / {len(by_path)}")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(offsets))
    temp.replace(path)
    return offsets


def read_image(f, location):
    f.seek(location[0])
    with Image.open(io.BytesIO(f.read(location[1]))) as im:
        return im.convert("RGB")


def pixel_hash(im):
    h = hashlib.sha256(str(im.size).encode())
    h.update(im.tobytes())
    return h.hexdigest()


def listings(path):
    with tarfile.open(path, "r:") as t:
        for m in t:
            if m.name.endswith(".json.gz"):
                with gzip.GzipFile(fileobj=t.extractfile(m)) as stream:
                    for raw in stream:
                        row = json.loads(raw)
                        yield {
                            "id": row["item_id"],
                            "market": row["domain_name"],
                            "main": row.get("main_image_id"),
                            "other": row.get("other_image_id", []),
                            "title": value(row, "item_name"),
                            "model": value(row, "model_number"),
                            "category": value(row, "product_type"),
                            "hint": hint(row),
                        }


def dump_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(r) for r in f if r.strip()]


def validate(dev, test):
    """Every query has one gallery positive. No training example uses a test ASIN."""
    all_pixels, all_ids = set(), set()
    for gallery, queries in (dev, test):
        ids = {r["id"] for r in gallery}
        qids = {r["id"] for r in queries}
        if len(ids) != len(gallery) or len(qids) != len(queries) or not qids <= ids:
            raise ValueError("Duplicate/missing product in split")
        if not ids.isdisjoint(all_ids):
            raise ValueError("Product leakage across development and test")
        all_ids.update(ids)
        for row in gallery + queries:
            if row["pixels"] in all_pixels:
                raise ValueError("Identical decoded photo reused")
            all_pixels.add(row["pixels"])
        titles = {r["id"]: words(r["title"]) for r in gallery}
        if any(words(q["hint"]) == titles[q["id"]] for q in queries):
            raise ValueError("Identical text in query and positive")


def prepare(data: Path, dev_n=10000, dev_q=500, test_n=100000, test_q=5000):
    locations = image_index(data)
    rows = list(listings(data / "abo-listings.tar"))
    mains = {r["main"] for r in rows}
    use = Counter(key for r in rows for key in set(r["other"]))
    rows.sort(key=lambda r: stable_key("listing/" + r["id"] + "/" + r["market"]))
    used_asins, used_images, pixel_hashes = set(), set(), set()
    pool = []
    audit = Counter()
    with (data / ARCHIVE).open("rb") as f:
        for r in rows:
            key = r["main"]
            if (
                not r["title"]
                or r["id"] in used_asins
                or key in used_images
                or key not in locations
            ):
                continue
            h = pixel_hash(read_image(f, locations[key]))
            if h in pixel_hashes:
                audit["discarded_duplicate_gallery_pixels"] += 1
                continue
            used_asins.add(r["id"])
            used_images.add(key)
            pixel_hashes.add(h)
            pool.append({**r, "pixels": h, "offset": locations[key]})
            if len(pool) % 10000 == 0:
                print(f"Validated {len(pool):,} gallery photos", flush=True)
            if len(pool) == dev_n + test_n:
                break
        if len(pool) < dev_n + test_n:
            raise ValueError("Not enough distinct gallery products")
        result = {}
        for split, products, count in (
            ("dev", pool[:dev_n], dev_q),
            ("test", pool[dev_n:], test_q),
        ):
            gallery = [
                {
                    k: r[k]
                    for k in (
                        "id",
                        "main",
                        "title",
                        "model",
                        "category",
                        "market",
                        "pixels",
                        "offset",
                    )
                }
                for r in products
            ]
            queries = []
            for r in sorted(products, key=lambda r: stable_key("query/" + r["id"])):
                text = words(r["hint"])
                if len(text) < 2 or text == words(r["title"]) or r["id"].lower() in text:
                    continue
                for k in sorted(r["other"], key=stable_key):
                    if k not in locations or k in mains or use[k] != 1:
                        continue
                    h = pixel_hash(read_image(f, locations[k]))
                    if h in pixel_hashes:
                        audit["discarded_duplicate_query_pixels"] += 1
                        continue
                    pixel_hashes.add(h)
                    queries.append(
                        {
                            "id": r["id"],
                            "photo": k,
                            "hint": r["hint"],
                            "pixels": h,
                            "offset": locations[k],
                        }
                    )
                    break
                if len(queries) == count:
                    break
            if len(queries) != count:
                raise ValueError(f"Only {len(queries)} eligible queries in {split}")
            result[split] = gallery, queries
    validate(result["dev"], result["test"])
    report = dict(
        seed=SEED,
        source_listings=len(rows),
        unique_pictures=len(pixel_hashes),
        **audit,
        overlapping_products=0,
        identical_photos=0,
        identical_query_titles=0,
    )
    for split, (gallery, queries) in result.items():
        dump_jsonl(data / (split + "-gallery.jsonl"), gallery)
        dump_jsonl(data / (split + "-queries.jsonl"), queries)
        labels = {r["id"]: r["category"] for r in gallery}
        report[split] = dict(
            gallery=len(gallery),
            queries=len(queries),
            common_categories=Counter(labels[q["id"]] for q in queries).most_common(10),
        )
    (data / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    prepare(a.data)
