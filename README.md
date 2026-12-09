# Explainable Semantic Textual Similarity

> Status: **day 2 of 10.** Data pipeline, evaluation, non-neural baselines and the
> bi-/cross-encoders are done.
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
| M3 | Alignment model (soft word alignment, IDF weights, learned calibration) | *(todo, day 3)* |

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

Training (`src/training.py: train_neural`): MSE loss on `score / 5`, AdamW (lr 2e-5,
weight decay 0.01 except biases and LayerNorm), batch 16, 4 epochs, linear warm-up over
10% of steps then linear decay, gradient clipping at 1.0. The epoch with the best
validation Spearman is kept (early stopping, patience 2). These are the Sentence-BERT
defaults (Reimers & Gurevych, 2019); tuning comes on day 3.

## Training

```bash
python -m src.training --config configs/baseline.yaml   # B0, B1 (about 1 min)
python -m src.training --config configs/neural.yaml     # M1a, M1b, M2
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

Neural models (day 2, single seed; 3 seeds and tuning on day 3):

| Model | Params | STS-B dev | STS-B test | SICK test | PAWS test | ms / pair (CPU, batch 64) |
|---|---|---|---|---|---|---|
| M1a bi-encoder, DistilRoBERTa | 82M | 0.879 / 0.878 | 0.849 [0.835, 0.864] / 0.843 | 0.810 / 0.735 | 0.587 | 6.6 |
| M1b bi-encoder, MiniLM | 23M | **0.898** / 0.895 | **0.860** [0.845, 0.875] / 0.855 | **0.838** / 0.780 | **0.600** | 1.7 |
| M2 cross-encoder, DistilRoBERTa | 82M | 0.880 / 0.879 | 0.852 [0.836, 0.868] / 0.843 | 0.778 / 0.718 | 0.519 | 5.9 |

(Pearson / Spearman; brackets: 95% bootstrap CI. Full tables: `results/neural/metrics.md`,
significance: `results/neural/significance.md`, learning curves: `results/neural/history.json`.)

Observations so far:
- All neural models beat the best baseline by about +0.19 Pearson on STS-B test (p < 0.001).
- The three neural models are **not** significantly different from each other on STS-B test
  (all p > 0.09). The cross-encoder does not yet show its usual advantage: its dev score was
  still rising at epoch 3-4, so its learning rate and number of epochs are tuned on day 3.
- The cross-encoder transfers worst to SICK (0.778) and is at chance on PAWS (0.519): fitting
  STS-B does not teach sensitivity to word order. The bi-encoders are only slightly better
  on PAWS (about 0.59-0.60).

Baseline observations:
- SIF weighting gains +0.20 Pearson over plain GloVe averaging (p < 0.001, paired bootstrap):
  down-weighting frequent words matters more than the vectors themselves.
- Jaccard vs TF-IDF is not significantly different (p = 0.42).
- Every bag-of-words model is at chance on PAWS (AUC 0.48-0.53): PAWS pairs share about 89%
  of their words whatever the label, so word order must be modelled.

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
│   ├── advanced.py          # bi-encoder, cross-encoder (alignment model: day 3)
│   └── utils.py             # seeding, config, tokeniser
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py        # metrics, bootstrap CIs, paired tests
│   └── inference.py         # load a checkpoint, validate input, score + timing
├── notebooks/
│   ├── exploration.ipynb
│   └── analysis.ipynb       # (day 7)
├── configs/
│   ├── config.yaml          # shared paths, seed, evaluation settings
│   ├── baseline.yaml
│   └── neural.yaml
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
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
