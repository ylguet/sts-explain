"""Neural STS models.

M1  Bi-encoder (siamese network, Reimers & Gurevych, 2019): each sentence is
    encoded *separately* by the same transformer, token vectors are pooled into
    one sentence vector, and similarity is the cosine between the two vectors.
    Fast (sentence vectors can be cached) and its token vectors are reused by
    the alignment model on day 3.

M2  Cross-encoder (Devlin et al., 2019): both sentences are fed *together*
    (``<s> s1 </s></s> s2 </s>``) so every token can attend to every token of
    the other sentence; a regression head on the first token predicts the
    score. Usually more accurate, but slower and a black box.

Both output a similarity in [0, 1] during training (target = gold / 5) and a
0-5 score from :meth:`NeuralSTSModel.predict`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

MAX_SCORE = 5.0
POOLINGS = ("mean", "cls", "max")


def pick_device(preferred: str = "auto") -> torch.device:
    """Return CUDA if available, else CPU, unless ``preferred`` names a device.

    Apple-Silicon MPS is opt-in (``device: mps``): with recent PyTorch builds on
    macOS 14 it aborts the whole process (an uncaught Objective-C exception in
    ``MPSNDArray``), which cannot be caught from Python.
    """
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def pool(hidden: torch.Tensor, mask: torch.Tensor, strategy: str = "mean") -> torch.Tensor:
    """Turn token vectors ``(B, T, H)`` into one sentence vector ``(B, H)``.

    Args:
        hidden: Last-layer token representations.
        mask: Attention mask ``(B, T)``; 1 for real tokens, 0 for padding.
        strategy: ``"mean"`` (average of real tokens), ``"cls"`` (first token)
            or ``"max"`` (element-wise maximum over real tokens).
    """
    if strategy == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    if strategy == "mean":
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    if strategy == "max":
        # Padding positions are set to a very negative value so they never win the max.
        return hidden.masked_fill(m == 0, torch.finfo(hidden.dtype).min).max(1).values
    raise ValueError(f"unknown pooling {strategy!r}, choose from {POOLINGS}")


class BiEncoder(nn.Module):
    """Siamese transformer: shared encoder, pooling, cosine similarity."""

    def __init__(self, encoder_name: str, pooling: str = "mean", freeze_encoder: bool = False) -> None:
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling {pooling!r}")
        self.encoder = AutoModel.from_pretrained(encoder_name)
        self.pooling = pooling
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def token_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Contextual vector of every token, shape ``(B, T, H)`` (used for alignments)."""
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Sentence vectors, shape ``(B, H)``."""
        return pool(self.token_embeddings(input_ids, attention_mask), attention_mask, self.pooling)

    def forward(self, a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cosine similarity between the two tokenised sentence batches, shape ``(B,)``."""
        ua = self.encode(a["input_ids"], a["attention_mask"])
        ub = self.encode(b["input_ids"], b["attention_mask"])
        return F.cosine_similarity(ua, ub, dim=-1)


class CrossEncoder(nn.Module):
    """Joint encoding of the pair, regression head on the first token, sigmoid to [0, 1]."""

    def __init__(self, encoder_name: str, dropout: float = 0.1, freeze_encoder: bool = False) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, pair: dict[str, torch.Tensor]) -> torch.Tensor:
        """Similarity in [0, 1] for each pair, shape ``(B,)``."""
        hidden = self.encoder(**pair).last_hidden_state
        return torch.sigmoid(self.head(hidden[:, 0]).squeeze(-1))


class NeuralSTSModel:
    """Wraps a bi- or cross-encoder with its tokenizer: batching, prediction, saving.

    Args:
        kind: ``"bi_encoder"`` or ``"cross_encoder"``.
        encoder: Hugging Face model id or a local directory.
        pooling: Bi-encoder pooling strategy.
        freeze_encoder: Train only the head (cross) / nothing but use as-is (bi).
        max_length: Maximum subword tokens per sentence (per pair for cross).
        device: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"mps"``.
        name: Name used in result tables and checkpoint folders.
    """

    def __init__(
        self,
        kind: str,
        encoder: str,
        pooling: str = "mean",
        freeze_encoder: bool = False,
        max_length: int = 128,
        dropout: float = 0.1,
        device: str = "auto",
        name: str | None = None,
    ) -> None:
        if kind not in {"bi_encoder", "cross_encoder"}:
            raise ValueError(f"unknown kind {kind!r}")
        self.kind = kind
        self.encoder_name = encoder
        self.pooling = pooling
        self.freeze_encoder = freeze_encoder
        self.max_length = max_length
        self.dropout = dropout
        self.name = name or kind
        self.device = pick_device(device)
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(encoder)
        if kind == "bi_encoder":
            self.net: nn.Module = BiEncoder(encoder, pooling, freeze_encoder)
        else:
            self.net = CrossEncoder(encoder, dropout, freeze_encoder)
        self.net.to(self.device)

    # ----------------------------------------------------------------- batching
    def _tok(self, texts: Sequence[str], pair: Sequence[str] | None = None) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(list(texts), list(pair) if pair is not None else None, padding=True,
                             truncation=True, max_length=self.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def scores(self, s1: Sequence[str], s2: Sequence[str]) -> torch.Tensor:
        """Similarity in [0, 1] for one batch, *with* gradients (used in training)."""
        if self.kind == "bi_encoder":
            return self.net(self._tok(s1), self._tok(s2))
        return self.net(self._tok(s1, s2))

    @torch.no_grad()
    def predict(self, s1: Sequence[str], s2: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Scores on the 0-5 scale for all pairs (evaluation mode, no gradients)."""
        self.net.eval()
        out = []
        for i in range(0, len(s1), batch_size):
            sim = self.scores(s1[i:i + batch_size], s2[i:i + batch_size])
            out.append(sim.float().cpu().numpy())
        if not out:
            return np.zeros(0)
        return np.clip(np.concatenate(out), 0.0, 1.0) * MAX_SCORE

    # -------------------------------------------------------------- persistence
    def n_parameters(self) -> int:
        """Total number of parameters (shown in the demo)."""
        return sum(p.numel() for p in self.net.parameters())

    def size_mb(self) -> float:
        """Approximate model size in megabytes (float32 weights)."""
        return sum(p.numel() * p.element_size() for p in self.net.parameters()) / 2**20

    def save(self, directory: str | Path) -> None:
        """Save encoder + tokenizer (Hugging Face format), head weights and settings.

        The checkpoint loads without network access, which the Docker demo needs.
        """
        d = Path(directory)
        (d / "encoder").mkdir(parents=True, exist_ok=True)
        self.net.encoder.save_pretrained(d / "encoder")
        self.tokenizer.save_pretrained(d / "encoder")
        if self.kind == "cross_encoder":
            torch.save(self.net.head.state_dict(), d / "head.pt")
        meta = {"kind": self.kind, "base_encoder": self.encoder_name, "pooling": self.pooling,
                "max_length": self.max_length, "dropout": self.dropout, "name": self.name,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, device: str = "auto") -> "NeuralSTSModel":
        """Rebuild a model saved with :meth:`save`."""
        d = Path(directory)
        meta: dict[str, Any] = json.loads((d / "meta.json").read_text())
        model = cls(meta["kind"], str(d / "encoder"), pooling=meta["pooling"],
                    max_length=meta["max_length"], dropout=meta.get("dropout", 0.1),
                    device=device, name=meta["name"])
        model.encoder_name = meta["base_encoder"]
        if meta["kind"] == "cross_encoder":
            model.net.head.load_state_dict(torch.load(d / "head.pt", map_location=model.device))
        model.net.eval()
        return model


def build_neural(spec: dict[str, Any]) -> NeuralSTSModel:
    """Instantiate a neural model from a config entry ``{name, type, params}``."""
    params = dict(spec.get("params", {}))
    return NeuralSTSModel(kind=spec["type"], name=spec.get("name"), **params)
