import numpy as np
import pytest

from catalog import hint, validate, words
from evaluate import paired, positions, score, summary
from search import Ranker, model_keys, model_score
from vision import topk


def test_hint_is_independent_of_gallery_title_and_manufacturer_field():
    row = {
        "brand": [{"value": "Phone Brand"}],
        "model_name": [{"value": "Galaxy S9"}],
        "product_type": [{"value": "CELLULAR_PHONE_CASE"}],
    }
    baseline = hint(row)
    row.update(
        item_name=[{"value": "Leaked title"}],
        model_number=[{"value": "GOLD123"}],
        item_id="ASIN_LEAK",
    )
    assert hint(row) == baseline and "s9" in baseline


def test_disjoint_gallery_and_query_checks():
    def sample(i):
        return (
            [dict(id=i, pixels=f"g{i}", title="official listing")],
            [dict(id=i, pixels=f"q{i}", hint="short query")],
        )

    validate(sample(0), sample(1))
    with pytest.raises(ValueError, match="leakage"):
        validate(sample(0), sample(0))
    a = sample(1)
    a[1][0]["pixels"] = "g0"
    with pytest.raises(ValueError, match="photo"):
        validate(sample(0), a)
    a = sample(1)
    a[1][0]["hint"] = "Official Listing!"
    with pytest.raises(ValueError, match="Identical text"):
        validate(sample(0), a)


def test_exact_cosine_ties_and_batching():
    g = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    q = np.eye(2)
    indexes, scores = topk(q, g, 2, batch=1)
    assert indexes.tolist() == [[0, 1], [2, 0]]
    assert np.allclose(scores, [[1, 1], [1, 0]])


def test_device_generations():
    def key(text):
        return model_keys(words(text))

    q = key("Apple iPhone 14 Pro Max")
    assert model_score(q, key("iPhone 14 Pro Max")) > model_score(q, key("iPhone 14 Pro"))
    assert model_score(q, key("iphone 13 pro max")) < 0
    assert key("Galaxy J 7 Prime") == key("Galaxy J7 Prime")
    assert model_score(set(), key("iphone 14")) == 0


def test_title_and_model_can_swap_similar_products_without_using_ids():
    gallery = [
        {"id": "want", "title": "Black case for Galaxy S9", "model": "S9"},
        {"id": "other", "title": "Black case for Galaxy S8", "model": "S8"},
    ]
    f = Ranker(gallery).features(
        ["black phone case s8"], np.array([[0, 1]]), np.array([[0.91, 0.90]])
    )
    assert f.order().tolist() == [[0, 1]]
    assert f.order(0.1, 0.2).tolist() == [[1, 0]]
    f = Ranker(gallery).features([""], np.array([[0, 1]]), np.array([[0.91, 0.9]]))
    assert f.order(0.2, 0.15).tolist() == [[0, 1]]


def test_candidate_miss_stays_in_denominator():
    match = np.array([[False, True, False], [False, False, False]])
    r = positions(match, np.array([[1, 2, 0], [2, 1, 0]]))
    assert r.tolist() == [1, 0] and score(r)["recall_at_10"] == 0.5
    with pytest.raises(ValueError):
        summary({"image": r, "reranked": np.array([1, 2])}, ["shoes", "phone"])


def test_cutoff_and_paired_delta():
    r = paired(np.array([0, 1, 10, 11, 20]), np.array([0, 11, 10, 10, 1]))
    assert r["gained"] == 2 and r["lost"] == 1 and r["delta_pp"] == pytest.approx(20)


def test_rank_export_keeps_photo_comparisons_without_source_ids():
    from evaluate import rank_fields

    product, query, gallery, flag = rank_fields("item", "side", "front", "CELLULAR_PHONE_CASE")
    assert flag == 1 and product != "item" and query != gallery
    assert rank_fields("item", "front", "side", "OTHER") == [product, gallery, query, 0]


def test_published_ranks_reproduce_both_summaries():
    from pathlib import Path

    from evaluate import verify

    results = Path(__file__).with_name("results")
    assert (results / "cross-market" / "metrics.json").is_file()
    assert len(verify(results)) == 5000
