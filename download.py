"""Fetch versioned resources with range resume and content verification."""

from __future__ import annotations

import hashlib
import http.client
import json
import sys
import time
import urllib.request
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, path: Path, sha256: str | None = None, size: int | None = None) -> Path:
    """Never treat a partial file or a failed checksum as a usable download."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if (size is None or path.stat().st_size == size) and (not sha256 or digest(path) == sha256):
            return path
        raise ValueError(f"{path} failed verification. Move it aside before retrying.")
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(8):
        try:
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset and offset == size and sha256 and digest(tmp) == sha256:
                tmp.replace(path)
                return path
            if size and offset >= size:
                tmp.unlink()
                offset = 0
            headers = {"User-Agent": "research-benchmark/1.0", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=100
            ) as r:
                if r.status == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise OSError("Server returned a different byte range")
                else:
                    offset = 0
                expected = int(r.headers.get("Content-Length", 0))
                with tmp.open("ab" if offset else "wb") as out:
                    while block := r.read(1024 * 1024):
                        out.write(block)
                length = tmp.stat().st_size
                if (expected and length - offset != expected) or (size and length != size):
                    raise OSError(f"Short download: {length} bytes for {path}")
            if sha256 and digest(tmp) != sha256:
                tmp.unlink()
                raise OSError(f"Checksum failed for {path}")
            tmp.replace(path)
            return path
        except (OSError, TimeoutError, http.client.IncompleteRead) as e:
            if attempt == 7:
                raise
            print(f"Retry {attempt + 1}: {path.name} ({e})", file=sys.stderr, flush=True)
            time.sleep(min(2**attempt, 45))
    raise RuntimeError("Unreachable")


def assets(root: Path, manifest: Path | None = None) -> None:
    manifest = manifest or Path(__file__).with_name("assets.json")
    for spec in json.loads(manifest.read_text()):
        path = root / spec["path"]
        print(f"Checking {path}", flush=True)
        fetch(spec["url"], path, spec["sha256"], spec["size"])


if __name__ == "__main__":
    assets(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data"))
