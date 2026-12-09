# Explainable Semantic Textual Similarity

> Status: **day 1 of 10.** Data pipeline, evaluation and non-neural baselines are done.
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
| M1 | Bi-encoder (siamese transformer, mean pooling, cosine) | *(todo, day 2)* |
| M2 | Cross-encoder (RoBERTa regression head) | *(todo, day 2)* |
| M3 | Alignment model (soft word alignment, IDF weights, learned calibration) | *(todo, day 3)* |

Baseline similarities are unsupervised; a linear map to the 0-5 scale is fitted on STS-B
train so that MAE and the `|pred - gold| > 1` error analysis are meaningful.

## Training

```bash
python -m src.training --config configs/baseline.yaml
```

Writes `results/<config name>/metrics.json`, `metrics.md`, `significance.md` and
per-pair predictions. Seeds are fixed in `configs/config.yaml`.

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

First observations:
- SIF weighting gains +0.20 Pearson over plain GloVe averaging (p < 0.001, paired bootstrap):
  down-weighting frequent words matters more than the vectors themselves.
- Jaccard vs TF-IDF is not significantly different (p = 0.42).
- Every bag-of-words model is at chance on PAWS (AUC 0.48-0.53): PAWS pairs share about 89%
  of their words whatever the label, so word order must be modelled.

## Demo

*(todo, day 8)*: `streamlit run app.py`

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
│   ├── advanced.py          # (day 2-3) bi-encoder, cross-encoder, alignment model
│   └── utils.py             # seeding, config, tokeniser
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py        # metrics, bootstrap CIs, paired tests
│   └── inference.py         # (day 2)
├── notebooks/
│   ├── exploration.ipynb
│   └── analysis.ipynb       # (day 7)
├── configs/
│   ├── config.yaml          # shared paths, seed, evaluation settings
│   └── baseline.yaml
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
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
