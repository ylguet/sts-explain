# Explainable Semantic Textual Similarity

> Status: **day 4 of 10.** Data pipeline, evaluation, non-neural baselines, the
> bi-/cross-encoders and the explainable alignment model (M3) are trained, tuned and
> evaluated over 3 seeds; four post-hoc explanation methods are implemented and checked
> against M3's exact explanations.
> Sections marked *(todo)* are filled in on later days.

## Overview

Semantic Textual Similarity (STS) scores how close two sentences are in meaning, from 0
(unrelated) to 5 (equivalent). Strong neural models solve STS-B well, but they are black
boxes: they do not say *which* words or phrases make two sentences similar or different.

This project compares (i) lexical and static-embedding baselines, (ii) a bi-encoder and a
cross-encoder, and (iii) an alignment-based model whose score is computed directly from a
word-to-word alignment, so its explanation is faithful by construction. Post-hoc
explanation methods (attention, Integrated Gradients, LIME, occlusion) are evaluated
against it for faithfulness (ERASER comprehensiveness / sufficiency) and plausibility
(e-SNLI human highlights).

Research questions:
- **RQ1** How much accuracy does the cross-encoder gain over interpretable models?
- **RQ2** Are post-hoc explanations as faithful and plausible as by-design alignments?
- **RQ3** Which phenomena (negation, word order, numbers) break the models, and do the explanations reveal it?

## Installation

**Prerequisites:** Python 3.10+ (developed with 3.11), optionally CUDA for training.

```bash
git clone <your-repo>
cd sts-explain
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

```bash
python data/scripts/download.py     # Parquet files from the Hugging Face Hub -> data/raw/
python -m src.preprocessing         # normalised tables -> data/processed/
```

| Dataset | Use | Train | Validation | Test | Label |
|---|---|---|---|---|---|
| STS-B (Cer et al., 2017) | main task | 5,706 | 1,498 | 1,378 | score 0-5 |
| SICK-R (Marelli et al., 2014) | cross-dataset test | 4,439 | 495 | 4,906 | relatedness 1-5, rescaled to 0-5 |
| PAWS (Zhang et al., 2019) | word-order robustness | 49,349 | 7,994 | 7,982 | paraphrase yes/no |
| e-SNLI, ERASER version (DeYoung et al., 2020) | explanation plausibility (day 5) | 549k | 9.8k | 9.8k | human token highlights |

Preprocessing: Unicode NFKC normalisation, whitespace collapsing, PAWS detokenisation
(`"Paris , France"` -> `"Paris, France"`), removal of empty and duplicate pairs, SICK
scores rescaled with `(s - 1) * 5 / 4`. STS-B keeps its genre (news / captions / forum)
and sub-corpus for error analysis; SICK keeps its entailment label.

SICK note: no single Hub mirror has both the official split and the relatedness scores, so
the official split (`yangwang825/sick`) is joined with the scores (`mteb/sickr-sts`) on the
case- and whitespace-insensitive sentence pair; all 9,840 pairs match.

Exploration (score distributions, lengths, word overlap vs score, PAWS):
`notebooks/exploration.ipynb`, figures in `results/figures/`.

## Model Architecture

| ID | Model | Status |
|---|---|---|
| B0a | Jaccard overlap of word sets | done |
| B0b | TF-IDF (1-2 grams) cosine | done |
| B1a | Averaged GloVe 300d, cosine | done |
| B1b | SIF-weighted GloVe + first principal component removed (Arora et al., 2017) | done |
| M1a | Bi-encoder on DistilRoBERTa (82M): siamese encoder, mean pooling, cosine | done |
| M1b | Bi-encoder on all-MiniLM-L6-v2 (23M, already sentence-trained) | done |
| M2 | Cross-encoder on DistilRoBERTa: joint encoding, 2-layer regression head, sigmoid | done |
| M3 | Alignment model on MiniLM: soft word alignment, IDF weights, learned calibration | done |

Baseline similarities are unsupervised; a linear map to the 0-5 scale is fitted on STS-B
train so that MAE and the `|pred - gold| > 1` error analysis are meaningful.

**Bi-encoder** (`models/advanced.py: BiEncoder`): each sentence goes through the same
transformer separately; token vectors are averaged (mean pooling, padding excluded) and the
score is the cosine of the two sentence vectors. Training target: `gold / 5`.

**Cross-encoder** (`CrossEncoder`): the pair is encoded jointly (`<s> s1 </s></s> s2 </s>`),
so attention connects the two sentences; a `Linear-Tanh-Linear` head on the first token plus a
sigmoid gives a value in [0, 1].

M1a and M2 share the same backbone (DistilRoBERTa), so their difference isolates the
architecture (separate vs joint encoding).

**Alignment model M3** (`AlignmentModel`, explainable by design). The two sentences are
encoded separately (like the bi-encoder), then compared word by word:

1. `S_ij = cos(a_i, b_j)`: similarity of every token of A with every token of B.
2. `m_i = Σ_j softmax_j(S_ij / τ) · S_ij`: how well token `a_i` is matched in B (a soft
   maximum; τ is learned, starting at 0.05).
3. `P = Σ_i w_i m_i / Σ_i w_i` (A covered by B) and likewise `R` (B covered by A), with token
   weights `w` = IDF computed on the training sentences, so rare content words count more
   than "a" or "the". Special tokens and padding get weight 0.
4. `raw = (P + R) / 2`, then `score = 5 · sigmoid(α (raw − β))`.

Because `raw` is a weighted sum over tokens, each token's contribution is exact:
`Σ contrib_a + Σ contrib_b = raw` (tested in `tests/test_model.py`), and the calibration is
monotonic, so the explanation returned by `NeuralSTSModel.explain()` is faithful by
construction. `α, β` start from a least-squares fit of `logit(score / 5)` on `raw` over 1,000
training pairs; the non-encoder parameters (τ, α, β) use a learning rate of 1e-3.

Training (`src/training.py: train_neural`): MSE loss on `score / 5`, AdamW (lr 2e-5,
weight decay 0.01 except biases and LayerNorm), batch 16, 4 epochs, linear warm-up over
10% of steps then linear decay, gradient clipping at 1.0. The epoch with the best
validation Spearman is kept (early stopping, patience 2). These are the Sentence-BERT
defaults (Reimers & Gurevych, 2019).

**Tuning** (`configs/tuning/`, dev set only, the test set is never used for selection):
learning rate 1e-5 / 2e-5 / 5e-5 for M1b and M3, and 2e-5 / 4e-5 with 6 epochs for M2. The
bi-encoder and M3 are insensitive to the learning rate (dev Spearman within 0.003), so they
keep 2e-5; the cross-encoder improves from 0.879 to 0.885 with lr 4e-5 and up to 6 epochs.
Full grid: `results/tuning.md`.

## Training

```bash
python -m src.training --config configs/baseline.yaml   # B0, B1 (about 1 min)
python -m src.training --config configs/neural.yaml     # M1a, M1b, M2 (day-2 single seed)
python -m src.training --config configs/tuning/tune_bi_m3.yaml   # learning-rate grids
python -m src.training --config configs/tuning/tune_cross.yaml
python -m src.training --config configs/final.yaml        # M1b + M3, 3 seeds (~50 min CPU)
python -m src.training --config configs/final_cross.yaml  # M2, 3 seeds (~70 min CPU)
python -m src.report tuning results/neural results/tune_bi_m3 results/tune_cross
python -m src.report seeds results/final results/final_cross
python -m src.report significance results/baseline results/neural results/final results/final_cross
```

Training uses CUDA when available, otherwise the CPU. Apple-Silicon GPUs (MPS) are opt-in
(`device: mps` under `params`): recent PyTorch builds abort on macOS 14 with MPS.

Writes `results/<config name>/metrics.json`, `metrics.md`, `significance.md` and
per-pair predictions; neural runs also write `history.json` (loss and dev scores per epoch)
and save checkpoints to `models/checkpoints/<model>/`. Seeds are fixed in `configs/config.yaml`.

## Evaluation

- **Pearson / Spearman** correlation with gold scores (the standard STS-B metrics).
- **MAE / RMSE** on the 0-5 scale (basis of the error analysis).
- **ROC-AUC** on PAWS (binary labels; 0.5 = chance).
- **95% bootstrap confidence intervals** (1,000 resamples) for every metric, and **paired
  bootstrap tests** between models on the same test pairs.

Baseline results (Pearson [95% CI] / Spearman; PAWS: ROC-AUC):

| Model | STS-B dev | STS-B test | SICK test | PAWS test |
|---|---|---|---|---|
| Jaccard | 0.645 [0.615, 0.674] / 0.649 | 0.568 [0.532, 0.601] / 0.565 | 0.583 / 0.576 | 0.503 |
| TF-IDF | 0.669 [0.640, 0.694] / 0.681 | 0.580 [0.543, 0.617] / 0.568 | 0.594 / 0.584 | 0.528 |
| GloVe avg | 0.548 [0.512, 0.585] / 0.609 | 0.466 [0.422, 0.508] / 0.470 | 0.632 / 0.555 | 0.480 |
| GloVe SIF | **0.757** [0.736, 0.777] / 0.755 | **0.665** [0.632, 0.694] / 0.629 | **0.684** / 0.582 | 0.484 |

Neural models, final configuration, **mean ± std over 3 seeds** (42, 43, 44); Pearson,
PAWS: ROC-AUC:

| Model | Params | STS-B dev | STS-B test | SICK test | PAWS test | ms / pair (CPU, batch 64) |
|---|---|---|---|---|---|---|
| M1b bi-encoder, MiniLM | 23M | **0.898** ± 0.001 | **0.860** ± 0.002 | **0.839** ± 0.001 | 0.603 ± 0.007 | 2.4 |
| M2 cross-encoder, DistilRoBERTa | 82M | 0.887 ± 0.003 | 0.859 ± 0.005 | 0.787 ± 0.005 | 0.521 ± 0.005 | 7.2 |
| M3 alignment, MiniLM (explainable) | 23M | 0.888 ± 0.001 | 0.859 ± 0.001 | 0.827 ± 0.001 | **0.651** ± 0.004 | 2.6 |
| M1a bi-encoder, DistilRoBERTa (day 2, 1 seed) | 82M | 0.879 | 0.849 | 0.810 | 0.587 | 6.6 |

(Per-seed results with 95% bootstrap CIs: `results/final/metrics.md`,
`results/final_cross/metrics.md`; summary: `results/seeds.md`; paired tests across all
models: `results/significance.md`; learning curves: `history.json` in each run folder.)

Observations:
- All neural models beat the best baseline (GloVe SIF) by about +0.19 Pearson on STS-B test
  (p < 0.001, paired bootstrap).
- **RQ1:** on STS-B test the three tuned models are statistically tied (pairwise
  p > 0.6): the explainable alignment model M3 loses nothing in accuracy (0.859 vs 0.860),
  with the same size and speed as the bi-encoder. Seed variance is small (std ≤ 0.005), the
  cross-encoder being the least stable.
- The cross-encoder's usual advantage does not appear even after tuning. Likely causes:
  DistilRoBERTa is a general model while MiniLM was already trained on sentence pairs,
  and STS-B is small (5.7k pairs) for learning a joint head from scratch.
- **PAWS:** M3 is the most sensitive to word order (AUC 0.651, 95% CI [0.639, 0.663], which
  does not overlap the bi-encoder's [0.587, 0.612]). Token-level matching notices when a
  word's context changes, whereas mean pooling averages it away. The cross-encoder is at
  chance (0.52) and transfers worst to SICK (0.787): it overfits STS-B's style.
- M3's dev Pearson is 0.01 below the bi-encoder but its Spearman is equal (0.894 vs 0.895):
  the sigmoid calibration ranks pairs as well but compresses the extremes of the scale.

Baseline observations:
- SIF weighting gains +0.20 Pearson over plain GloVe averaging (p < 0.001, paired bootstrap):
  down-weighting frequent words matters more than the vectors themselves.
- Jaccard vs TF-IDF is not significantly different (p = 0.42).
- Every bag-of-words model is at chance on PAWS (AUC 0.48-0.53): PAWS pairs share about 89%
  of their words whatever the label, so word order must be modelled.

## Explanations

```bash
python -m src.explain --config configs/explain.yaml   # ~15 min on CPU
```

All methods (`src/explain.py`) give one importance value per **word** of each sentence
(subword scores are summed), so models with different tokenisers, and the e-SNLI human
highlights used on day 5, are compared on the same units. Positive = the word makes the
pair more similar, negative = it makes it less similar.

| Method | Idea | Signed | Needs |
|---|---|---|---|
| Occlusion (Li et al., 2016) | score(pair) − score(pair without the word) | yes | predictions only |
| LIME (Ribeiro et al., 2016) | 300 random word deletions in both sentences, weighted linear fit | yes | predictions only |
| Integrated Gradients (Sundararajan et al., 2017) | gradient integrated from a `[PAD]` baseline to the input embeddings, 32 steps | yes | gradients |
| Attention rollout (Abnar & Zuidema, 2020) | attention through all layers, heads averaged, residual included | no | attention maps |
| **M3 alignment** (by design) | each word's exact share of the score: `0.5·w_i·(m_i − P)` × calibration slope | yes | M3 only |

**Checking post-hoc methods against a known truth.** M3's score is exactly a weighted sum
of word matches, so its word contributions are known. Applying the post-hoc methods to M3
tells us how well each one recovers the truth (100 random STS-B test pairs, Spearman per
pair, mean [95% bootstrap CI]):

| Method (on M3) | Spearman with M3's exact explanation | Same "most dissimilar" word | ms / pair |
|---|---|---|---|
| Occlusion | **0.733** [0.702, 0.764] | **63%** | 36 |
| LIME | 0.711 [0.666, 0.749] | 54% | 343 |
| Integrated Gradients | 0.575 [0.526, 0.624] | 50% | 87 |
| Attention rollout | −0.019 [−0.071, 0.032] | n/a (unsigned) | 26 |

Agreement between methods on the black-box models (mean Spearman over the same pairs):

| | Occl.–LIME | Occl.–IG | LIME–IG | Attention–others |
|---|---|---|---|---|
| Bi-encoder (MiniLM) | 0.76 | 0.43 | 0.47 | −0.01 to 0.07 |
| Cross-encoder (DistilRoBERTa) | 0.74 | 0.62 | 0.65 | 0.16 to 0.22 |

Full tables: `results/explanations/agreement.md`; every attribution:
`results/explanations/attributions.jsonl`; figures: `results/figures/explain_*.png` (all
models × methods on four hand-picked pairs) and `results/figures/m3_matrix_*.png` (M3's
word-similarity matrix, best matches outlined).

Observations:
- **Attention is not an explanation here:** rollout is almost uniform and uncorrelated with
  the true contributions (ρ ≈ 0), in line with Jain & Wallace (2019). It mostly highlights
  punctuation.
- **Perturbation methods recover the truth best.** Occlusion is both the most faithful and
  one of the cheapest; LIME is close but 10× slower and its local linear fit explains only
  about two thirds of the variance (R² ≈ 0.66).
- **IG is less reliable for siamese models.** Its completeness check holds (error < 0.002
  score points for MiniLM, 0.02 for the cross-encoder), but with a `[PAD]` baseline both
  sentences become identical, so the baseline already scores about 5/5 and IG explains the
  distance from "identical" rather than from "unrelated".
- **On clear cases occlusion names the deciding word for all three models:** "not"
  (negation pair), "Three" (number pair, vs "Two"), "man" (hypernym pair, vs "Someone").
  On the negation pair LIME and IG agree (`results/figures/explain_negation.png`).
- **Word order:** "The dog chased the cat" / "The cat chased the dog" scores 4.95 (bi),
  4.46 (cross) and 4.78 (M3). No method finds a word to blame (every word has its exact
  twin), and M3's matrix shows why: each word aligns with itself, regardless of its role.
  This is the PAWS failure seen on day 3, made visible.

## Demo

*(todo, day 8)*: `streamlit run app.py`

Command-line scoring of one pair (used by the demo):

```bash
python -m src.inference --model models/checkpoints/bi_minilm \
    --s1 "A man is playing a guitar." --s2 "Someone is playing an instrument."
```

## Docker

*(todo, day 8)*

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

## Project Structure

```
sts-explain/
├── data/
│   ├── raw/                 # downloads (git-ignored)
│   ├── processed/           # normalised tables (git-ignored)
│   └── scripts/download.py
├── models/
│   ├── baseline.py          # Jaccard, TF-IDF, GloVe avg / SIF
│   ├── advanced.py          # bi-encoder, cross-encoder, alignment model (M3)
│   └── utils.py             # seeding, config, tokeniser
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py        # metrics, bootstrap CIs, paired tests
│   ├── inference.py         # load a checkpoint, validate input, score + timing
│   ├── explain.py           # occlusion, LIME, Integrated Gradients, attention, M3 truth
│   ├── explain_plots.py     # word-importance and alignment-matrix figures
│   └── report.py            # tuning, multi-seed and cross-run significance tables
├── notebooks/
│   ├── exploration.ipynb
│   └── analysis.ipynb       # (day 7)
├── configs/
│   ├── config.yaml          # shared paths, seed, evaluation settings
│   ├── baseline.yaml
│   ├── neural.yaml
│   ├── final.yaml           # tuned M1b + M3, 3 seeds
│   ├── final_cross.yaml     # tuned M2, 3 seeds
│   ├── explain.yaml         # day-4 explanation experiment
│   └── tuning/              # learning-rate grids (dev set only)
├── results/                 # metrics, significance tables, figures
├── tests/                   # pytest unit tests
├── app.py                   # (day 8) Streamlit demo
├── Dockerfile               # (day 8)
├── requirements.txt
└── README.md
```

Run the tests with `python -m pytest`.

## Future Work

*(todo)*

## References

- Arora, Liang & Ma (2017). A Simple but Tough-to-Beat Baseline for Sentence Embeddings. ICLR.
- Cer et al. (2017). SemEval-2017 Task 1: Semantic Textual Similarity. SemEval.
- DeYoung et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.
- Marelli et al. (2014). A SICK cure for the evaluation of compositional distributional semantic models. LREC.
- Pennington, Socher & Manning (2014). GloVe: Global Vectors for Word Representation. EMNLP.
- Zhang, Baldridge & He (2019). PAWS: Paraphrase Adversaries from Word Scrambling. NAACL.
- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
- Reimers & Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
- Wang et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS.
- Zhang et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.
- Abnar & Zuidema (2020). Quantifying Attention Flow in Transformers. ACL.
- Jain & Wallace (2019). Attention is not Explanation. NAACL.
- Li, Monroe & Jurafsky (2016). Understanding Neural Networks through Representation Erasure. arXiv:1612.08220.
- Ribeiro, Singh & Guestrin (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
- Sundararajan, Taly & Yan (2017). Axiomatic Attribution for Deep Networks. ICML.
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
