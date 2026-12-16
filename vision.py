"""Embed catalog and query photos once and run exact cosine top-k retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from catalog import ARCHIVE, read_image, read_jsonl
from download import digest


class ClipVision:
    """OpenAI CLIP ViT-B/32 vision tower, including its 512-D projection."""

    def __init__(self, model_root: Path, device="cpu"):
        import torch
        from transformers import CLIPVisionModelWithProjection

        self.torch = torch
        dl = model_root / "clip"
        self.model = (
            CLIPVisionModelWithProjection.from_pretrained(
                dl, local_files_only=True, weights_only=True
            )
            .eval()
            .to(device)
        )
        spec = json.loads((dl / "preprocessor_config.json").read_text())
        self.mean = np.array(spec["image_mean"], dtype=np.float32)[:, None, None]
        self.std = np.array(spec["image_std"], dtype=np.float32)[:, None, None]
        self.size = spec["size"]
        self.device = device

    def preprocess(self, image):
        # Match CLIP's short-edge bicubic resize and centered square crop.
        size = self.size
        image = image.convert("RGB")
        w, h = image.size
        scale = min(h, w)
        w, h = int(w * size / scale), int(h * size / scale)
        image = image.resize((w, h), resample=Image.Resampling.BICUBIC)
        x, y = (w - size) // 2, (h - size) // 2
        image = image.crop((x, y, x + size, y + size))
        return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)

    def encode(self, images):
        torch = self.torch
        z = np.stack([self.preprocess(im) for im in images]).astype(np.float32) / 255
        x = torch.from_numpy(np.ascontiguousarray((z - self.mean) / self.std)).to(self.device)
        with torch.inference_mode():
            vectors = self.model(pixel_values=x).image_embeds.float()
            return torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()


def embed(data, models, device, batch=32):
    enc = ClipVision(models, device)
    weights = digest(models / "clip" / "pytorch_model.bin")
    started = time.monotonic()
    for split in ("dev", "test"):
        for typ in ("queries", "gallery"):
            stem = f"{split}-{typ}"
            src = data / (stem + ".jsonl")
            rows = read_jsonl(src)
            key = hashlib.sha256(
                (digest(src) + weights + device + "resize224-v1").encode()
            ).hexdigest()
            dst = data / (stem + ".npy")
            stamp = data / (stem + ".key")
            if dst.is_file() and stamp.is_file() and stamp.read_text() == key:
                continue
            cache = data / "checkpoints" / key
            cache.mkdir(parents=True, exist_ok=True)
            files = []
            with (data / ARCHIVE).open("rb") as f:
                for i in range(0, len(rows), 1024):
                    file = cache / f"{i:06d}.npy"
                    block = rows[i : i + 1024]
                    if not file.exists():
                        vectors = []
                        for j in range(0, len(block), batch):
                            ims = [read_image(f, r["offset"]) for r in block[j : j + batch]]
                            vectors.append(enc.encode(ims))
                        z = np.vstack(vectors)
                        if not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
                            raise ValueError("Bad image embedding")
                        tmp = file.with_suffix(".tmp.npy")
                        np.save(tmp, z)
                        tmp.replace(file)
                    files.append(file)
                    print(
                        f"{stem} {i + len(block):,}/{len(rows):,} • {time.monotonic() - started:.0f}s",
                        flush=True,
                    )
            np.save(dst, np.concatenate([np.load(file) for file in files]))
            stamp.write_text(key)


def topk(queries, gallery, k, batch=64):
    """Exact top-k with gallery order as a deterministic tiebreaker at the cutoff."""
    if k <= 0 or not len(gallery):
        raise ValueError("Need a nonempty gallery and positive k")
    k = min(k, len(gallery))
    indexes, values = [], []
    for start in range(0, len(queries), batch):
        sim = queries[start : start + batch] @ gallery.T
        cutoff = np.partition(sim, -k, axis=1)[:, -k]
        for row, score in zip(sim, cutoff, strict=True):
            ix = np.flatnonzero(row >= score)
            ix = ix[np.argsort(-row[ix], kind="stable")[:k]]
            indexes.append(ix)
            values.append(row[ix])
    return np.array(indexes), np.array(values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    embed(a.data, a.models or a.data, a.device, a.batch)
