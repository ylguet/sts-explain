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

M3  Alignment model (explainable by design): token vectors from a bi-encoder
    are compared word by word; each token is softly aligned to its best match
    in the other sentence, and the sentence score is a weighted average of
    these token match scores (in the spirit of BERTScore, Zhang et al., 2020).
    Because the score is *exactly* the sum of per-token contributions, the
    explanation returned by :meth:`AlignmentModel.explain` is faithful by
    construction rather than a post-hoc approximation.

All output a similarity in [0, 1] during training (target = gold / 5) and a
0-5 score from :meth:`NeuralSTSModel.predict`.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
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


def _run_encoder(encoder: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                 inputs_embeds: torch.Tensor | None = None, **extra: torch.Tensor) -> torch.Tensor:
    """Last hidden state, from token ids or (if given) precomputed word embeddings."""
    if inputs_embeds is not None:
        return encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **extra).last_hidden_state
    return encoder(input_ids=input_ids, attention_mask=attention_mask, **extra).last_hidden_state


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

    def token_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                         inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """Contextual vector of every token, shape ``(B, T, H)``.

        ``inputs_embeds`` replaces the word-embedding lookup (Integrated Gradients
        interpolates in that space, see ``src/explain.py``).
        """
        return _run_encoder(self.encoder, input_ids, attention_mask, inputs_embeds)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
               inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """Sentence vectors, shape ``(B, H)``."""
        return pool(self.token_embeddings(input_ids, attention_mask, inputs_embeds), attention_mask, self.pooling)

    def forward(self, a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cosine similarity between the two tokenised sentence batches, shape ``(B,)``."""
        ua = self.encode(a["input_ids"], a["attention_mask"], a.get("inputs_embeds"))
        ub = self.encode(b["input_ids"], b["attention_mask"], b.get("inputs_embeds"))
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
        extra = {k: v for k, v in pair.items() if k == "token_type_ids"}
        hidden = _run_encoder(self.encoder, pair["input_ids"], pair["attention_mask"],
                              pair.get("inputs_embeds"), **extra)
        return torch.sigmoid(self.head(hidden[:, 0]).squeeze(-1))


class AlignmentModel(nn.Module):
    """M3: soft word alignment + token weights + monotonic calibration.

    For sentence A (tokens ``a_i``) and B (tokens ``b_j``) with contextual
    vectors from a shared encoder:

    1. ``S_ij = cos(a_i, b_j)``                         token similarity matrix
    2. ``m_i = sum_j softmax_j(S_ij / tau) * S_ij``     soft best match of a_i in B
       (``tau -> 0`` gives the hard maximum, i.e. greedy alignment)
    3. ``P = sum_i w_i m_i / sum_i w_i``                 A -> B coverage, likewise R for B -> A
    4. ``raw = (P + R) / 2``                             symmetric, *linear* in the token terms
    5. ``sim = sigmoid(alpha * (raw - beta))``           monotonic calibration to [0, 1]

    Token weights ``w`` are uniform, IDF (computed on the training corpus) or
    learned (``softplus`` of a linear layer on the token vector). Special and
    padding tokens get weight 0 and are never aligned to.

    Args:
        encoder_name: Hugging Face model id or local folder.
        weighting: ``"uniform"``, ``"idf"`` or ``"learned"``.
        tau: Initial alignment temperature (learned in log space).
        learn_tau: Train ``tau`` (otherwise fixed).
        calibrate: Use the learned sigmoid calibration (else ``sim = raw`` clipped).
        vocab_size: Size of the IDF table (tokenizer vocabulary).
    """

    def __init__(self, encoder_name: str, weighting: str = "idf", tau: float = 0.05,
                 learn_tau: bool = True, calibrate: bool = True, vocab_size: int | None = None,
                 freeze_encoder: bool = False) -> None:
        super().__init__()
        if weighting not in {"uniform", "idf", "learned"}:
            raise ValueError(f"unknown weighting {weighting!r}")
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        vocab_size = vocab_size or self.encoder.config.vocab_size
        self.weighting = weighting
        self.calibrate = calibrate
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)), requires_grad=learn_tau)
        # IDF table (1.0 = neutral until fitted); a buffer, so it is saved but not trained.
        self.register_buffer("idf", torch.ones(vocab_size))
        self.weight_layer = nn.Linear(hidden, 1) if weighting == "learned" else None
        if self.weight_layer is not None:
            nn.init.zeros_(self.weight_layer.weight)       # start from uniform weights
            nn.init.constant_(self.weight_layer.bias, 0.5413)  # softplus(0.5413) = 1
        # Calibration sigmoid(alpha * (raw - beta)); init roughly maps raw 0.5..1 to 0..1.
        self.alpha = nn.Parameter(torch.tensor(8.0))
        self.beta = nn.Parameter(torch.tensor(0.75))
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    @property
    def tau(self) -> torch.Tensor:
        """Alignment temperature (stored as a log so it stays positive)."""
        return self.log_tau.exp()

    def fit_idf(self, token_id_lists: list[list[int]]) -> None:
        """Set ``idf[t] = log((N + 1) / (df(t) + 1)) + 1`` from tokenised training sentences."""
        df = Counter(t for ids in token_id_lists for t in set(ids))
        n = len(token_id_lists)
        idf = torch.full_like(self.idf, math.log((n + 1) / 1) + 1)  # unseen tokens: maximal idf
        for t, c in df.items():
            if t < idf.numel():
                idf[t] = math.log((n + 1) / (c + 1)) + 1
        self.idf.copy_(idf)

    def _embed(self, enc: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """L2-normalised token vectors ``(B, T, H)`` and token weights ``(B, T)`` (0 = ignored)."""
        hidden = _run_encoder(self.encoder, enc["input_ids"], enc["attention_mask"], enc.get("inputs_embeds"))
        valid = enc["attention_mask"].bool() & ~enc["special_tokens_mask"].bool()
        if self.weighting == "idf":
            w = self.idf[enc["input_ids"]]
        elif self.weighting == "learned":
            w = F.softplus(self.weight_layer(hidden).squeeze(-1))
        else:
            w = torch.ones_like(enc["input_ids"], dtype=hidden.dtype)
        w = w * valid.to(hidden.dtype)
        return F.normalize(hidden, dim=-1), w

    def components(self, a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Every intermediate quantity: similarity matrix, matches, weights, P, R, raw, sim."""
        ha, wa = self._embed(a)
        hb, wb = self._embed(b)
        sim_matrix = ha @ hb.transpose(1, 2)                       # (B, Ta, Tb)
        neg = torch.finfo(sim_matrix.dtype).min
        valid_a, valid_b = wa > 0, wb > 0
        # a -> b: softmax over b's valid tokens
        logits_ab = (sim_matrix / self.tau).masked_fill(~valid_b.unsqueeze(1), neg)
        att_ab = logits_ab.softmax(-1)
        match_a = (att_ab * sim_matrix).sum(-1)                    # (B, Ta)
        logits_ba = (sim_matrix / self.tau).masked_fill(~valid_a.unsqueeze(2), neg)
        att_ba = logits_ba.softmax(1)
        match_b = (att_ba * sim_matrix).sum(1)                     # (B, Tb)
        na = wa / wa.sum(-1, keepdim=True).clamp(min=1e-9)          # normalised weights
        nb = wb / wb.sum(-1, keepdim=True).clamp(min=1e-9)
        precision = (na * match_a).sum(-1)
        recall = (nb * match_b).sum(-1)
        raw = 0.5 * (precision + recall)
        sim = torch.sigmoid(self.alpha * (raw - self.beta)) if self.calibrate else raw.clamp(0, 1)
        return {"sim_matrix": sim_matrix, "att_ab": att_ab, "att_ba": att_ba,
                "match_a": match_a, "match_b": match_b, "weight_a": na, "weight_b": nb,
                "contrib_a": 0.5 * na * match_a, "contrib_b": 0.5 * nb * match_b,
                "precision": precision, "recall": recall, "raw": raw, "sim": sim}

    def forward(self, a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Similarity in [0, 1] for each pair, shape ``(B,)``."""
        return self.components(a, b)["sim"]


class NeuralSTSModel:
    """Wraps a bi- or cross-encoder with its tokenizer: batching, prediction, saving.

    Args:
        kind: ``"bi_encoder"``, ``"cross_encoder"`` or ``"alignment"``.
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
        weighting: str = "idf",
        tau: float = 0.05,
        learn_tau: bool = True,
        calibrate: bool = True,
    ) -> None:
        if kind not in {"bi_encoder", "cross_encoder", "alignment"}:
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
        self.align_kwargs = {"weighting": weighting, "tau": tau, "learn_tau": learn_tau, "calibrate": calibrate}
        if kind == "bi_encoder":
            self.net: nn.Module = BiEncoder(encoder, pooling, freeze_encoder)
        elif kind == "alignment":
            self.net = AlignmentModel(encoder, vocab_size=len(self.tokenizer),
                                      freeze_encoder=freeze_encoder, **self.align_kwargs)
        else:
            self.net = CrossEncoder(encoder, dropout, freeze_encoder)
        self.net.to(self.device)

    # ----------------------------------------------------------------- batching
    def _tok(self, texts: Sequence[str], pair: Sequence[str] | None = None) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(list(texts), list(pair) if pair is not None else None, padding=True,
                             truncation=True, max_length=self.max_length, return_tensors="pt",
                             return_special_tokens_mask=self.kind == "alignment")
        return {k: v.to(self.device) for k, v in enc.items()}

    def prepare(self, s1: Sequence[str], s2: Sequence[str], y: np.ndarray, n_calib: int = 1000,
                seed: int = 0) -> None:
        """Set up corpus-dependent parts before training (alignment model only).

        1. IDF table from the training sentences (if ``weighting == "idf"``).
        2. Warm start of the calibration ``sigmoid(alpha * (raw - beta))``: a least-squares
           fit of ``logit(y / 5)`` on ``raw`` over a sample of training pairs, so training
           does not start from an arbitrary score scale.
        """
        if self.kind != "alignment":
            return
        if self.net.weighting == "idf":
            ids = self.tokenizer(list(s1) + list(s2), add_special_tokens=False)["input_ids"]
            self.net.fit_idf(ids)
            self.net.to(self.device)
        if not self.net.calibrate:
            return
        idx = np.random.default_rng(seed).permutation(len(s1))[:n_calib]
        raws = []
        self.net.eval()
        with torch.no_grad():
            for i in range(0, len(idx), 64):
                j = idx[i:i + 64]
                c = self.net.components(self._tok([s1[k] for k in j]), self._tok([s2[k] for k in j]))
                raws.append(c["raw"].cpu().numpy())
        raw = np.concatenate(raws)
        target = np.clip(np.asarray(y, float)[idx] / MAX_SCORE, 0.02, 0.98)
        slope, intercept = np.polyfit(raw, np.log(target / (1 - target)), 1)
        if slope > 0:
            self.net.alpha.data.fill_(float(slope))
            self.net.beta.data.fill_(float(-intercept / slope))

    def scores(self, s1: Sequence[str], s2: Sequence[str]) -> torch.Tensor:
        """Similarity in [0, 1] for one batch, *with* gradients (used in training)."""
        if self.kind in {"bi_encoder", "alignment"}:
            return self.net(self._tok(s1), self._tok(s2))
        return self.net(self._tok(s1, s2))

    @torch.no_grad()
    def explain(self, s1: str, s2: str) -> dict[str, Any]:
        """Token-level explanation of one pair (alignment model only).

        Returns the tokens of each sentence (special tokens removed), the token
        similarity matrix, each token's best match and its contribution to the
        raw score. ``sum(contrib_a) + sum(contrib_b) == raw`` exactly; the final
        0-5 score is the monotonic calibration of ``raw``.
        """
        if self.kind != "alignment":
            raise ValueError("explain() is only defined for the alignment model; "
                             "post-hoc explanations for other models come in src/explain.py")
        self.net.eval()
        a, b = self._tok([s1]), self._tok([s2])
        c = self.net.components(a, b)
        keep_a = (c["weight_a"][0] > 0).cpu().numpy()
        keep_b = (c["weight_b"][0] > 0).cpu().numpy()
        toks_a = np.array(self.tokenizer.convert_ids_to_tokens(a["input_ids"][0].tolist()))[keep_a]
        toks_b = np.array(self.tokenizer.convert_ids_to_tokens(b["input_ids"][0].tolist()))[keep_b]
        sm = c["sim_matrix"][0].cpu().numpy()[np.ix_(keep_a, keep_b)]
        return {
            "tokens_a": toks_a.tolist(), "tokens_b": toks_b.tolist(), "sim_matrix": sm,
            "best_match_a": [toks_b[j] for j in sm.argmax(1)], "best_match_b": [toks_a[i] for i in sm.argmax(0)],
            "match_a": c["match_a"][0].cpu().numpy()[keep_a], "match_b": c["match_b"][0].cpu().numpy()[keep_b],
            "weight_a": c["weight_a"][0].cpu().numpy()[keep_a], "weight_b": c["weight_b"][0].cpu().numpy()[keep_b],
            "contrib_a": c["contrib_a"][0].cpu().numpy()[keep_a], "contrib_b": c["contrib_b"][0].cpu().numpy()[keep_b],
            "precision": float(c["precision"][0]), "recall": float(c["recall"][0]),
            "raw": float(c["raw"][0]), "score": float(c["sim"][0]) * MAX_SCORE,
        }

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
        elif self.kind == "alignment":  # everything except the encoder: idf, tau, calibration, weights
            torch.save({k: v for k, v in self.net.state_dict().items() if not k.startswith("encoder.")},
                       d / "head.pt")
        meta = {"kind": self.kind, "base_encoder": self.encoder_name, "pooling": self.pooling,
                "max_length": self.max_length, "dropout": self.dropout, "name": self.name,
                "align": self.align_kwargs,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, device: str = "auto") -> "NeuralSTSModel":
        """Rebuild a model saved with :meth:`save`."""
        d = Path(directory)
        meta: dict[str, Any] = json.loads((d / "meta.json").read_text())
        model = cls(meta["kind"], str(d / "encoder"), pooling=meta["pooling"],
                    max_length=meta["max_length"], dropout=meta.get("dropout", 0.1),
                    device=device, name=meta["name"], **meta.get("align", {}))
        model.encoder_name = meta["base_encoder"]
        if meta["kind"] == "cross_encoder":
            model.net.head.load_state_dict(torch.load(d / "head.pt", map_location=model.device))
        elif meta["kind"] == "alignment":
            missing = model.net.load_state_dict(torch.load(d / "head.pt", map_location=model.device), strict=False)
            assert not [k for k in missing.missing_keys if not k.startswith("encoder.")], missing
        model.net.eval()
        return model


def build_neural(spec: dict[str, Any]) -> NeuralSTSModel:
    """Instantiate a neural model from a config entry ``{name, type, params}``."""
    params = dict(spec.get("params", {}))
    return NeuralSTSModel(kind=spec["type"], name=spec.get("name"), **params)
