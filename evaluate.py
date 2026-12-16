"""Tune only on disjoint development products, then score every test query once."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from catalog import read_jsonl, stable_key, validate
from search import CANDIDATES, retrieve

GRID = (0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


def positions(match, order):
    """One positive per query. A zero position means it missed the candidate pool."""
    hits = np.take_along_axis(match, order, axis=1)
    return np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 0)


def get_match(gallery, queries, features):
    lookup = {g["id"]: i for i, g in enumerate(gallery)}
    gold = np.array([lookup[q["id"]] for q in queries])
    return features.indexes == gold[:, None]


def recall_at_10(r):
    return (r > 0) & (r <= 10)


def score(r):
    ok = recall_at_10(r)
    return {
        "recall_at_10": float(ok.mean()),
        "hits": int(ok.sum()),
        "recall_at_1": float((r == 1).mean()),
        "mrr_at_10": float((ok / np.maximum(r, 1)).mean()),
    }


def tune(data, out):
    gallery, q, f = retrieve(data, "dev")
    match = get_match(gallery, q, f)
    rows = []
    for a in GRID:
        for b in GRID:
            rows.append(
                dict(title_weight=a, model_weight=b, **score(positions(match, f.order(a, b))))
            )
    # Resolve ties by MRR and then by smaller changes to the CLIP order.
    best = max(
        rows, key=lambda r: (r["hits"], r["mrr_at_10"], -r["title_weight"] - r["model_weight"])
    )
    params = {k: best[k] for k in ("title_weight", "model_weight")}
    with (out / "development.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    print("Development baseline", rows[0], "selected", best)


def paired(before, after):
    d = recall_at_10(after).astype(int) - recall_at_10(before).astype(int)
    rng = np.random.default_rng(42)
    # Sufficient statistic for a paired bootstrap over {-1,0,1} hit differences.
    draws = rng.multinomial(len(d), np.bincount(d + 1, minlength=3) / len(d), size=10000)
    boot = (draws[:, 2] - draws[:, 0]) / len(d)
    return {
        "delta_pp": float(100 * d.mean()),
        "ci95_pp": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
        "gained": int((d == 1).sum()),
        "lost": int((d == -1).sum()),
    }


def summary(positions_by_method, category):
    ranks = positions_by_method
    baseline = ranks["image"]
    final = ranks["reranked"]
    if not all(np.array_equal(r > 0, baseline > 0) for r in ranks.values()):
        raise ValueError("A reranker cannot recover a missing candidate")
    result = {
        "queries": len(baseline),
        "candidate_pool": CANDIDATES,
        "pool_recall": float((baseline > 0).mean()),
        **{k: score(r) for k, r in ranks.items()},
        "change": paired(baseline, final),
    }
    phone = np.array(category) == "CELLULAR_PHONE_CASE"
    for label, keep in [("phone_cases", phone), ("remaining_categories", ~phone)]:
        if keep.any():
            result[label] = {
                "queries": int(keep.sum()),
                "image": score(baseline[keep]),
                "reranked": score(final[keep]),
                "change": paired(baseline[keep], final[keep]),
            }
    return result


def run(data, out):
    params = json.loads((out / "params.json").read_text())
    gallery, q, f = retrieve(data, "test")
    validate(
        (read_jsonl(data / "dev-gallery.jsonl"), read_jsonl(data / "dev-queries.jsonl")),
        (gallery, q),
    )
    record(out, gallery, q, f, params)
    shutil.copyfile(data / "split.json", out / "split.json")


def rank_fields(product, query_photo, gallery_photo, category):
    """Keep stable keys for overlap checks, without distributing source identifiers."""
    keys = [stable_key(s).hex()[:16] for s in (product, query_photo, gallery_photo)]
    return [*keys, int(category == "CELLULAR_PHONE_CASE")]


def record(out, gallery, q, f, params):
    match = get_match(gallery, q, f)
    configs = {
        "image": {},
        "with_title": {"title_weight": params["title_weight"]},
        "reranked": params,
    }
    ranks = {k: positions(match, f.order(**v)) for k, v in configs.items()}
    by_id = {r["id"]: r for r in gallery}
    categories = [by_id[r["id"]]["category"] for r in q]
    with (out / "ranks.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["product_key", "query_key", "gallery_key", "phone_case", *ranks])
        for i, r in enumerate(q):
            writer.writerow(
                [
                    *rank_fields(r["id"], r["photo"], by_id[r["id"]]["main"], categories[i]),
                    *(int(rk[i]) for rk in ranks.values()),
                ]
            )
    results = {"gallery": len(gallery), **summary(ranks, categories)}
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def verify(out):
    with (out / "ranks.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len({r["product_key"] for r in rows}):
        raise ValueError("Duplicate evaluation product")
    photos = {r[k] for r in rows for k in ("query_key", "gallery_key")}
    if len(photos) != 2 * len(rows):
        raise ValueError("Duplicate query or gallery photo")
    if any(r["phone_case"] not in {"0", "1"} for r in rows):
        raise ValueError("Invalid category flag")
    categories = ["CELLULAR_PHONE_CASE" if r["phone_case"] == "1" else "OTHER" for r in rows]
    ranks = {k: np.array([int(r[k]) for r in rows]) for k in ("image", "with_title", "reranked")}
    if any(r.min() < 0 or r.max() > CANDIDATES for r in ranks.values()):
        raise ValueError("Invalid rank")
    meta = json.loads((out / "split.json").read_text())
    if meta["test"]["queries"] != len(rows):
        raise ValueError("Query count differs from catalog")
    stats = {"gallery": meta["test"]["gallery"], **summary(ranks, categories)}
    if stats != json.loads((out / "metrics.json").read_text()):
        raise ValueError("Stored summary does not match rank traces")
    if (out / "cross-market" / "metrics.json").exists():
        extra = verify(out / "cross-market")
        if extra & {r["product_key"] for r in rows}:
            raise ValueError("Queries repeated between primary and cross-market evaluations")
    print(f"Verified {len(rows):,} query ranks • {stats['change']['delta_pp']:+.2f} pp")
    return {r["product_key"] for r in rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["tune", "test", "verify", "all"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.out = a.out or Path("results" if a.action == "verify" else "runs/reproduction")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.action in ("tune", "all"):
        tune(a.data, a.out)
    if a.action in ("test", "all"):
        run(a.data, a.out)
    if a.action in ("test", "verify", "all"):
        verify(a.out)
