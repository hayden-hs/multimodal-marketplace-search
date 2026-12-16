# Multimodal Marketplace Search

Search a catalog with a product photo and an optional text hint. [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) retrieves 100 visually similar listings. A second stage uses title words and model numbers to distinguish near-identical products, such as phone cases made for different device generations.

## Results

Across **5,000 queries against 100,000 listings**, reranking raised Recall@10 by **7.10 percentage points**. It moved 435 products into the top ten and displaced 80. The paired 95% bootstrap interval for the gain was **6.24 to 7.96 points**.

| Method | Recall@10 | Top-10 hits | Recall@1 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| CLIP image only | 59.22% | 2,961 | 40.38% | 0.4633 |
| CLIP + title | 65.82% | 3,291 | 51.28% | 0.5614 |
| CLIP + title + model | **66.32%** | **3,316** | **56.58%** | **0.5968** |

Each query has one correct product. The image stage retrieved it in the first 100 results for 71.06% of queries, which caps what reranking can recover. For example, on query 2,597 the correct phone case moved from rank **92** to **47** with title evidence, then to **1** with model evidence.

## Evaluation design

- [Catalog construction](catalog.py) separates development products (500 queries, 10,000 listings) from test products. All 115,500 primary and development photos have distinct decoded pixels.
- Each primary query uses a different photo of the product and a constructed hint of up to 12 words from brand, model name, color and product type. Phone cases account for 2,470 queries. The [category breakdown](results/metrics.json) also shows results for the other 2,530.
- [Reranking](search.py) adds weighted title coverage and model agreement to cosine similarity. A [development sweep](results/development.csv) selected weights of 0.20 and 0.15. The interval uses 10,000 paired bootstrap draws.

A [separate check](results/cross-market/metrics.json) used real listing titles and photos from another country for 277 additional products. Recall@10 rose from 62.45% to 64.62%, but the interval for that gain included zero. Recall@1 fell from 28.16% to 23.10%. The primary result describes constructed queries, and its gain may differ for customer searches.

## Reproduce

The reference run used an **Apple M4 Pro CPU**, 24 GB unified memory and Python 3.12. From the repository root, verify both result tables and inspect the example without downloading models or photos.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python evaluate.py verify
python replay.py --query 2597
```

The full run downloads about 3.95 GB using the [pinned file hashes](assets.json). It builds the catalog, encodes photos, tunes on development products and applies the frozen weights to both evaluations.

```sh
python download.py data
python catalog.py
export OMP_NUM_THREADS=4
python vision.py
python evaluate.py all --out runs/reproduction
python cross_market.py all --out runs/reproduction
python evaluate.py verify --out runs/reproduction
python search.py --query 2597 --limit 5
```

Use `--image photo.jpg --hint "Galaxy A9 phone case"` in place of `--query 2597` to search with your own photo. Omit `--hint` for image-only retrieval. [Saved ranks](results/ranks.csv) use hashed product and photo identifiers. Rank zero means the product missed the candidate pool.

## Data credit

The listings, images and image metadata in [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html#download) are © Amazon.com and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both `abo-listings.tar` and `abo-images-small.tar` include `LICENSE-CC-BY-4.0.txt`.

The [2022 paper](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/static_html/ABO_CVPR2022.pdf#page=2) describes the original non-commercial license, CC BY-NC 4.0. The [AWS Open Data Registry](https://registry.opendata.aws/amazon-berkeley-objects/) confirms that all ABO assets moved to CC BY 4.0 in 2023.

The [dataset, archives and benchmarks](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html#attribution) were built by Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente, Jasmine Collins, Shubham Goel and Jitendra Malik.

This project selects a subset of listings, constructs queries and reports derived ranks. The original listings and images stay local.

## Model license and intended use

OpenAI publishes its [CLIP implementation](https://github.com/openai/CLIP/blob/main/LICENSE) under MIT. The [pinned CLIP ViT-B/32 model card](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/README.md) does not specify a separate license for the weights. It describes research use and places deployment outside its intended scope.

## Code license

The original code in this repository is licensed under the [MIT License](LICENSE). Third-party datasets, model weights and libraries retain their own terms.
