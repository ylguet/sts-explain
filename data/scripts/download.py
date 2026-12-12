"""Download every raw dataset used in the project from the Hugging Face Hub.

Files are fetched as the Hub's auto-converted Parquet shards, so no dataset
loading scripts are executed. Output: ``data/raw/<name>/<split>.parquet``.

Usage:
    python data/scripts/download.py                # all datasets
    python data/scripts/download.py stsb sick      # a subset
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"

# name -> (Hub repo id, config name, {hub split: our split})
SOURCES: dict[str, tuple[str, str, dict[str, str]]] = {
    # STS Benchmark (Cer et al., 2017): scores 0-5.
    "stsb": ("mteb/stsbenchmark-sts", "default",
             {"train": "train", "validation": "validation", "test": "test"}),
    # SICK (Marelli et al., 2014). No single Hub mirror has both the official
    # train/trial/test split and the relatedness scores, so we fetch two:
    # official splits + entailment labels ...
    "sick": ("yangwang825/sick", "default",
             {"train": "train", "validation": "validation", "test": "test"}),
    # ... and relatedness scores (1-5) for all pairs, joined in src/preprocessing.py.
    "sick_scores": ("mteb/sickr-sts", "default", {"test": "all"}),
    # PAWS (Zhang et al., 2019): adversarial paraphrases, binary labels.
    "paws": ("google-research-datasets/paws", "labeled_final",
             {"train": "train", "validation": "validation", "test": "test"}),
    # e-SNLI in ERASER format (DeYoung et al., 2020): human token highlights.
    "esnli": ("niurl/eraser_esnli", "default",
              {"train": "train", "val": "validation", "test": "test"}),
}


def _get(url: str) -> bytes:
    """Download ``url`` and return the body (follows redirects)."""
    req = urllib.request.Request(url, headers={"User-Agent": "sts-explain-course-project"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def parquet_urls(repo_id: str, config: str) -> dict[str, list[str]]:
    """Return ``{split: [parquet shard urls]}`` for a Hub dataset config."""
    listing = json.loads(_get(f"https://huggingface.co/api/datasets/{repo_id}/parquet"))
    if config not in listing:
        raise KeyError(f"{repo_id}: config {config!r} not found, available: {list(listing)}")
    return listing[config]


def download(name: str, force: bool = False) -> None:
    """Download all splits of dataset ``name`` into ``data/raw/<name>/``."""
    import pandas as pd  # imported lazily so ``--help`` works without pandas

    repo_id, config, split_map = SOURCES[name]
    out_dir = RAW_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    urls = parquet_urls(repo_id, config)
    for hub_split, our_split in split_map.items():
        out = out_dir / f"{our_split}.parquet"
        if out.exists() and not force:
            print(f"[skip] {out.relative_to(RAW_DIR.parent)} exists")
            continue
        tmp_files = []
        for i, url in enumerate(urls[hub_split]):
            tmp = out_dir / f".{our_split}.{i}.parquet"
            tmp.write_bytes(_get(url))
            tmp_files.append(tmp)
        df = pd.concat([pd.read_parquet(t) for t in tmp_files], ignore_index=True)
        df.to_parquet(out, index=False)
        for t in tmp_files:
            t.unlink()
        print(f"[ok]   {name}/{our_split}: {len(df):,} rows, columns={list(df.columns)}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: download the requested datasets."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help=f"datasets to fetch (default: all of {list(SOURCES)})")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    unknown = set(args.names) - set(SOURCES)
    if unknown:
        parser.error(f"unknown dataset(s) {sorted(unknown)}; choose from {list(SOURCES)}")
    for name in args.names or list(SOURCES):
        download(name, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
