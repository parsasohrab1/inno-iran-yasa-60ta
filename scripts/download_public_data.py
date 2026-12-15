#!/usr/bin/env python3
"""Download public surface-defect datasets for maturity level 5 validation.

Records source URL, licence, SHA-256, and download date (UTC) under data/real/.
Does not commit the image payloads (gitignored).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"

DATASETS = {
    "kolektorsdd2": {
        "url": "https://go.vicos.si/kolektorsdd2",
        "page": "https://www.vicos.si/resources/kolektorsdd2/",
        "licence": "CC BY-NC-SA 4.0",
        "extract_to": REAL / "kolektorsdd2",
        "zip_name": "kolektorsdd2.zip",
        "citation": "Božič et al., Computers in Industry, 2021 (KolektorSDD2)",
    },
    "magnetic-tile": {
        "url": "https://github.com/abin24/Magnetic-tile-defect-datasets./archive/refs/heads/master.zip",
        "page": "https://github.com/abin24/Magnetic-tile-defect-datasets.",
        "licence": "Research use (see repository README; cite Huang et al. IEEE TIM 2020)",
        "extract_to": REAL / "magnetic-tile",
        "zip_name": "magnetic-tile.zip",
        "citation": "Huang et al., IEEE Transactions on Industrial Informatics / TIM magnetic-tile set",
        "strip_top_dir": True,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip download (exists): {dest}")
        return
    req = Request(url, headers={"User-Agent": "iran-yasa-maturity5/1.0"})
    with urlopen(req, timeout=600) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def extract_zip(zip_path: Path, dest: Path, strip_top_dir: bool = False) -> None:
    if dest.exists() and any(dest.iterdir()):
        print(f"skip extract (exists): {dest}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_path)
        children = [p for p in tmp_path.iterdir()]
        if strip_top_dir and len(children) == 1 and children[0].is_dir():
            src = children[0]
        else:
            src = tmp_path
        for item in src.iterdir():
            target = dest / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)


def main(names: list[str] | None = None) -> Path:
    selected = names or list(DATASETS)
    provenance = {
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": {},
    }
    cache = REAL / "_cache"
    cache.mkdir(parents=True, exist_ok=True)

    for name in selected:
        meta = DATASETS[name]
        zip_path = cache / meta["zip_name"]
        print(f"== {name} ==")
        download(meta["url"], zip_path)
        digest = sha256_file(zip_path)
        (REAL / f"{name}.sha256").write_text(digest + "  " + meta["zip_name"] + "\n", encoding="utf-8")
        extract_zip(zip_path, meta["extract_to"], strip_top_dir=meta.get("strip_top_dir", False))
        provenance["datasets"][name] = {
            "url": meta["url"],
            "page": meta["page"],
            "licence": meta["licence"],
            "citation": meta["citation"],
            "sha256": digest,
            "bytes": zip_path.stat().st_size,
            "path": str(meta["extract_to"].relative_to(ROOT)),
        }
        print(f"sha256={digest}")

    out = REAL / "provenance.json"
    out.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", help="dataset keys (default: all)")
    args = p.parse_args()
    main(args.names or None)
