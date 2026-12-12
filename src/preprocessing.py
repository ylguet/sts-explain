"""Turn raw downloads into one clean, shared table format.

Every processed file ``data/processed/<dataset>_<split>.parquet`` has columns:

    pair_id  str    stable id "<dataset>-<split>-<row>"
    s1, s2   str    normalised sentences
    score    float  similarity on the 0-5 scale (NaN when the dataset has none)
    label    int    binary paraphrase label for PAWS (-1 elsewhere)
    dataset  str
    split    str
    genre    str    STS-B genre (news / captions / forum), "" elsewhere
    source   str    STS-B sub-corpus (headlines, MSRvid, ...), "" elsewhere
    entail   str    SICK entailment label, "" elsewhere (useful for error analysis)

Usage:
    python -m src.preprocessing            # process everything in data/raw
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from models.utils import load_config, resolve

COLUMNS = ["pair_id", "s1", "s2", "score", "label", "dataset", "split", "genre", "source", "entail"]
SPLITS = ["train", "validation", "test"]

_WS_RE = re.compile(r"\s+")
# PAWS comes from Wikipedia sentences tokenised with spaces before punctuation.
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?%)\]}'])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{])\s+")


def normalize_text(text: str, detokenize: bool = False) -> str:
    """Unicode-normalise (NFKC), trim and collapse whitespace.

    Args:
        text: Raw sentence.
        detokenize: Also remove spaces before punctuation (``"word ."`` -> ``"word."``),
            used for pre-tokenised corpora such as PAWS.
    """
    text = unicodedata.normalize("NFKC", str(text))
    text = _WS_RE.sub(" ", text).strip()
    if detokenize:
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
        text = text.replace(" n't", "n't").replace(" 's", "'s")
    return text


def rescale(scores: pd.Series, low: float, high: float) -> pd.Series:
    """Linearly map scores from ``[low, high]`` to the STS-B range ``[0, 5]``."""
    return (scores.astype(float) - low) * 5.0 / (high - low)


def _finish(df: pd.DataFrame, dataset: str, split: str, detokenize: bool = False) -> pd.DataFrame:
    """Normalise text, add ids / metadata, drop empty and duplicate pairs."""
    df = df.copy()
    df["s1"] = df["s1"].map(lambda t: normalize_text(t, detokenize))
    df["s2"] = df["s2"].map(lambda t: normalize_text(t, detokenize))
    df = df[(df["s1"] != "") & (df["s2"] != "")]
    df = df.drop_duplicates(subset=["s1", "s2"]).reset_index(drop=True)
    df["dataset"] = dataset
    df["split"] = split
    df["pair_id"] = [f"{dataset}-{split}-{i}" for i in range(len(df))]
    if "label" not in df:
        df["label"] = -1
    if "score" not in df:
        df["score"] = np.nan
    for col in ("genre", "source", "entail"):
        df[col] = df[col].fillna("").astype(str) if col in df else ""
    df["label"] = df["label"].astype(int)
    df["score"] = df["score"].astype(float)
    return df[COLUMNS]


def process_stsb(raw: pd.DataFrame, split: str) -> pd.DataFrame:
    """STS Benchmark: already 0-5."""
    df = raw.rename(columns={"sentence1": "s1", "sentence2": "s2", "dataset": "source"})
    # Train uses "main-forum", dev/test use "main-forums": unify to "forum".
    df["genre"] = df["genre"].str.replace("main-", "", regex=False).replace({"forums": "forum"})
    return _finish(df[["s1", "s2", "score", "genre", "source"]], "stsb", split)


SICK_ENTAILMENT = {0: "entailment", 1: "neutral", 2: "contradiction"}


def _pair_key(a: pd.Series, b: pd.Series) -> pd.Series:
    """Join key that ignores case and whitespace differences between mirrors."""
    norm = lambda s: s.map(lambda t: _WS_RE.sub(" ", str(t)).strip().lower())  # noqa: E731
    return norm(a) + " ||| " + norm(b)


def process_sick(raw: pd.DataFrame, split: str, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """SICK: join official split with relatedness scores (1-5), rescale to 0-5.

    Args:
        raw: Split from ``data/raw/sick`` (columns text1, text2, label = entailment id).
        split: Split name.
        scores: ``data/raw/sick_scores/all.parquet`` (sentence1, sentence2, score).
            Pairs without a score are dropped.
    """
    if scores is None:
        raise ValueError("SICK needs the relatedness table from data/raw/sick_scores")
    df = raw.rename(columns={"text1": "s1", "text2": "s2", "label": "entailment_id"})
    df["key"] = _pair_key(df["s1"], df["s2"])
    sc = scores.assign(key=_pair_key(scores["sentence1"], scores["sentence2"]))
    sc = sc.drop_duplicates("key")[["key", "score"]]
    df = df.merge(sc, on="key", how="inner")
    df["score"] = rescale(df["score"], 1.0, 5.0)
    df["entail"] = df["entailment_id"].astype(int).map(SICK_ENTAILMENT)
    return _finish(df[["s1", "s2", "score", "entail"]], "sick", split)


def process_paws(raw: pd.DataFrame, split: str) -> pd.DataFrame:
    """PAWS: binary label (1 = paraphrase), no graded score."""
    df = raw.rename(columns={"sentence1": "s1", "sentence2": "s2"})
    return _finish(df[["s1", "s2", "label"]], "paws", split, detokenize=True)


PROCESSORS = {"stsb": process_stsb, "sick": process_sick, "paws": process_paws}


def load_processed(dataset: str, split: str, processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Read one processed split (run ``python -m src.preprocessing`` first)."""
    path = resolve(processed_dir) / f"{dataset}_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run data/scripts/download.py then src.preprocessing")
    return pd.read_parquet(path)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: preprocess every raw dataset."""
    parser = argparse.ArgumentParser(description="Normalise raw datasets into data/processed.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    raw_dir, out_dir = resolve(cfg["paths"]["raw_dir"]), resolve(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset, fn in PROCESSORS.items():
        for split in SPLITS:
            src = raw_dir / dataset / f"{split}.parquet"
            if not src.exists():
                print(f"[skip] {src} not downloaded")
                continue
            raw = pd.read_parquet(src)
            if dataset == "sick":
                df = fn(raw, split, scores=pd.read_parquet(raw_dir / "sick_scores" / "all.parquet"))
            else:
                df = fn(raw, split)
            df.to_parquet(out_dir / f"{dataset}_{split}.parquet", index=False)
            dropped = len(raw) - len(df)
            print(f"[ok]   {dataset}/{split}: {len(df):,} pairs ({dropped} empty/duplicate dropped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
