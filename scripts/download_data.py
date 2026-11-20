"""Download the official data files into data/ and verify their size and SHA-256.

    uv run python scripts/download_data.py [--only test_demo] [--force]

Files that already exist with the expected hash are not downloaded again.
Stdlib only, so it also runs in a bare Colab or CI environment.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
# Pinned to the release tag of the contest/ submodule; hashes are checked anyway.
BASE_URL = "https://github.com/GDG-UAM/ml-contest-materials/releases/download/v1.0"
FILES = {
    "train_100k": (
        "train_100k.npz",
        413_201_540,
        "1c231e9a807c348b34290415f56e7c7b99543a81673a9d3cef1002b1a42e5668",
    ),
    "test_demo": (
        "test_demo.npz",
        1_654_340,
        "03fce51b3dacfaaa04418c4907def59874c4b6963c0561c9ccac83bbca90aac0",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid(path: Path, size: int, digest: str) -> bool:
    return path.exists() and path.stat().st_size == size and sha256(path) == digest


def download(name: str, force: bool = False) -> Path:
    fname, size, digest = FILES[name]
    path = DATA / fname
    if not force and is_valid(path, size, digest):
        print(f"ok        {path.relative_to(DATA.parent)} (hash verified)")
        return path
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"download  {BASE_URL}/{fname}")
    with urllib.request.urlopen(f"{BASE_URL}/{fname}") as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if not is_valid(tmp, size, digest):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{fname}: size or SHA-256 mismatch (has the release changed?)")
    tmp.replace(path)
    print(f"ok        {path.relative_to(DATA.parent)} (hash verified)")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--only", choices=sorted(FILES), action="append", help="download only these files"
    )
    ap.add_argument("--force", action="store_true", help="download even if a valid file exists")
    args = ap.parse_args(argv)
    for name in args.only or FILES:
        download(name, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
