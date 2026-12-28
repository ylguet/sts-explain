# Explainable Semantic Textual Similarity

> Status: **day 10 of 10, complete.** Data pipeline, evaluation, non-neural baselines, the
> bi-/cross-encoders and the explainable alignment model (M3) are trained, tuned and
> evaluated over 3 seeds; four post-hoc explanation methods are evaluated for
> faithfulness (ERASER) and plausibility (e-SNLI); robustness is broken down on SICK and
> PAWS; ablations and the final, multiple-comparison-corrected significance tests are done;
> the errors are analysed by phenomenon, by hand and through M3's explanations; a Streamlit
> demo and a Docker image serve the three final models with their explanations; the
> technical report is in [`report.pdf`](report.pdf).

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

## Evaluating the explanations

```bash
python -m src.explain_eval --config configs/explain_eval.yaml   # ~15 min on CPU
```

**Faithfulness** (ERASER, DeYoung et al., 2020) on the 100 STS-B test pairs explained
above. Words are ranked by importance (most similarity-supporting first); for 10/20/30/50% of
the words we measure the score drop when those words are **deleted** (comprehensiveness,
higher = better) and when **only** those words are kept (sufficiency, lower = better),
averaged over the four cut-offs (AOPC). A random ranking is the reference. STS points, mean
over pairs (95% CIs in `results/explanations/evaluation.md`):

| Method | Bi-encoder comp. ↑ / suff. ↓ | Cross-encoder comp. ↑ / suff. ↓ | M3 comp. ↑ / suff. ↓ |
|---|---|---|---|
| M3 alignment (by design) | – | – | 1.85 / −0.63 |
| Occlusion | 1.56 / −0.59 | 1.50 / −0.38 | 1.84 / −0.53 |
| LIME | 1.69 / **−0.80** | **1.67** / **−0.54** | 1.88 / **−0.87** |
| Integrated Gradients | **1.92** / 1.18 | 1.56 / −0.12 | **2.19** / 1.24 |
| Attention rollout | 0.55 / 0.52 | 0.36 / 1.20 | 0.62 / 0.92 |
| *Random* | *0.85 / 1.59* | *0.90 / 1.79* | *0.95 / 2.20* |

Negative sufficiency means that keeping only the top words gives a *higher* score than the
full pair: the words left out were the ones making the sentences differ.

**Plausibility** on e-SNLI (Camburu et al., 2018; ERASER version): 200 test pairs (100
contradiction, 100 neutral) where annotators highlighted the words that make the sentences
differ. We ask whether the words a method says **lower** similarity are the highlighted ones
(AUPRC over the words of the pair; R-precision = share of the top-|highlights| words that
are highlighted). About 15% of words are highlighted.

| Method | Bi-encoder AUPRC / R-prec. | Cross-encoder AUPRC / R-prec. | M3 AUPRC / R-prec. |
|---|---|---|---|
| M3 alignment (by design) | – | – | **0.610 / 0.510** |
| Occlusion | 0.525 / 0.442 | **0.457 / 0.364** | 0.563 / 0.480 |
| LIME | 0.469 / 0.381 | 0.439 / 0.343 | 0.513 / 0.422 |
| Integrated Gradients | **0.612 / 0.512** | 0.347 / 0.249 | **0.613 / 0.510** |
| Attention rollout | 0.295 / 0.173 | 0.339 / 0.196 | 0.301 / 0.179 |
| *Random* | *0.261 / 0.154* | *0.261 / 0.154* | *0.261 / 0.154* |

Observations (**RQ2**):
- **M3's by-design explanation is the only one that is good on every criterion:** exact by
  construction, as faithful as the best perturbation methods (comprehensiveness 1.85,
  sufficiency −0.63, CIs overlapping occlusion and LIME), as plausible as the best method
  (AUPRC 0.61), and the cheapest (12 ms per pair vs 36-800 ms).
- **No post-hoc method wins everywhere.** LIME is the most faithful by sufficiency but the
  least plausible signed method and the slowest. Integrated Gradients is the most plausible
  on the siamese models and has the highest comprehensiveness, but its sufficiency is close
  to random (1.2 vs 1.6). Its words matter when removed, but they are not enough on their
  own, which fits the `[PAD]`-baseline problem noted on day 4.
- **The cross-encoder is the hardest to explain:** every method is less plausible on it
  (best AUPRC 0.46 vs 0.61), consistent with its joint, entangled encoding.
- **Attention fails both tests:** its top words are *less* important than random ones
  (comprehensiveness 0.36-0.62 vs 0.85-0.95) and barely above chance for plausibility.

## Robustness: SICK and PAWS

```bash
python -m src.report robustness results/baseline results/final results/final_cross
```

Results by subgroup (mean over 3 seeds for the neural models; full tables in
`results/robustness.md`):

| Model | STS-B r: captions / news / forum | SICK r: entail. / neutral / contra. | SICK bias on contradictions | PAWS AUC | PAWS fooled |
|---|---|---|---|---|---|
| GloVe SIF | 0.766 / 0.666 / 0.462 | 0.505 / 0.670 / 0.213 | +0.39 | 0.484 | 79% |
| TF-IDF | 0.638 / 0.635 / 0.401 | 0.349 / 0.533 / 0.137 | +0.65 | 0.528 | 97% |
| M1b bi-encoder | **0.922** / 0.842 / 0.737 | **0.684** / 0.789 / 0.173 | **+0.40** | 0.603 | 99% |
| M2 cross-encoder | 0.916 / **0.864** / 0.738 | 0.633 / 0.740 / **0.202** | +0.71 | 0.521 | **96%** |
| M3 alignment | 0.917 / 0.839 / **0.756** | 0.635 / **0.806** / 0.195 | +0.92 | **0.651** | 100% |

*Bias* = mean (prediction − gold) in STS points; *fooled* = share of PAWS non-paraphrases
scored ≥ 4 / 5. Figure: `results/figures/paws_scores.png`.

Observations (**RQ3**):
- **Forum posts are the hardest genre** for every model (r 0.74-0.76 vs 0.92 on captions):
  they are long, informal and often only topically related.
- **Contradictions are overrated by every model.** Within SICK contradictions the
  correlation with gold is only about 0.2, and scores are too high by +0.4 (bi-encoder) to
  +0.9 (M3). M3 is the most affected: a contradiction usually differs by one word ("not",
  an antonym) while every other word aligns perfectly, so a word-matching score stays high.
  The day-4 explanation of the negation pair shows exactly this ("not" has a large negative
  contribution, but it is one word among eight).
- **PAWS fools every model.** Non-paraphrases with the same words in a different order get
  almost the same scores as true paraphrases (mean 4.69-4.83 vs 4.71-4.87), and 96-100% of
  them are scored ≥ 4. M3's better AUC (0.65) comes from slightly better *ranking*, not from
  separating the two classes. Training on STS-B alone does not teach word order. Training
  on PAWS, or adding position-aware alignment features, is left for future work.

## Final significance tests

```bash
python -m src.report final-significance results/baseline results/final results/final_cross
```

Paired bootstrap tests (1,000 resamples) between the best baseline and the three final
models (seed 42) on every test set: 18 comparisons, so p-values are **Holm-corrected**
(a bootstrap p of 0 is counted as 1/1000). Full table: `results/significance_final.md`.

| Comparison | STS-B test (r) | SICK test (r) | PAWS test (AUC) |
|---|---|---|---|
| Bi-encoder − GloVe SIF | +0.195\* | +0.154\* | +0.115\* |
| Bi-encoder − cross-encoder | +0.004 | **+0.046\*** | +0.077\* |
| Bi-encoder − M3 | +0.001 | +0.011\* | −0.051\* |
| Cross-encoder − M3 | −0.003 | −0.035\* | **−0.129\*** |

\* significant after Holm correction (adjusted p ≤ 0.018).

On the in-domain test set the three neural models cannot be told apart. Out of domain the
order is clear and significant: the bi-encoder transfers best to SICK, M3 is best on PAWS,
and the cross-encoder is last on both.

## Ablations

```bash
python -m src.training --config configs/ablation/ablation_a.yaml   # run both in parallel (~45 min)
python -m src.training --config configs/ablation/ablation_b.yaml
python -m src.report ablation results/ablation_a results/ablation_b
python -m src.explain_eval --config configs/ablation/explain_ablation.yaml --only plausibility
```

Each run changes **one** component of the final model and is compared with the full model
trained with the same seed (42). Δ = ablated − full; \* = significant paired bootstrap
difference after Holm correction over the 24 tests. The last column checks M3's by-design
explanation on the day-5 e-SNLI pairs (AUPRC; random = 0.261). Full tables:
`results/ablation.md`, `results/explanations_ablation/evaluation.md`.

| Ablation | STS-B test r (Δ) | SICK r (Δ) | PAWS AUC (Δ) | Explanation AUPRC |
|---|---|---|---|---|
| **Full M3** (IDF weights, learned τ, calibration, fine-tuned) | 0.858 | 0.827 | 0.651 | 0.610 |
| Uniform word weights (no IDF) | 0.858 (+0.000) | 0.830 (+0.003\*) | 0.636 (−0.014\*) | 0.581 |
| Learned word weights | 0.862 (+0.004) | 0.827 (+0.001) | 0.637 (−0.014\*) | 0.599 |
| Hard alignment (τ = 0.01) | 0.857 (−0.001\*) | 0.827 (+0.000\*) | 0.659 (+0.008\*) | 0.610 |
| Very soft alignment (τ = 0.5) | 0.839 (**−0.019\***) | 0.828 (+0.001) | 0.542 (**−0.108\***) | 0.612 |
| No calibration (score = (P+R)/2) | 0.857 (−0.001) | 0.834 (+0.008\*) | 0.623 (−0.028\*) | 0.589 |
| Frozen encoder (no fine-tuning) | 0.836 (**−0.022\***) | 0.797 (**−0.029\***) | 0.626 (−0.025\*) | 0.597 |
| **Full bi-encoder** (mean pooling) | 0.860 | 0.838 | 0.600 | – |
| First-token pooling | 0.838 (−0.022\*) | 0.832 (−0.005\*) | 0.640 (+0.041\*) | – |
| Max pooling | 0.726 (**−0.133\***) | 0.652 (**−0.185\***) | 0.682 (+0.082\*) | – |

Observations:
- **Fine-tuning matters most.** With a frozen MiniLM (only τ and the calibration trained,
  i.e. a calibrated BERTScore) M3 loses 0.02-0.03 everywhere. The alignment structure
  alone does not make a good STS model.
- **Sharp alignment is essential for word order.** A soft alignment (τ = 0.5), where each word
  is compared with a blur of the other sentence, behaves like a sentence-level average.
  PAWS AUC drops from 0.65 to 0.54 (near chance) and STS-B by 0.02. The learned τ settles
  at 0.047 in all three seeds (start 0.05), and a hard maximum (τ = 0.01) gives almost the
  same model.
- **Statistical vs practical significance:** the τ = 0.01 run differs from the full model by
  0.001 r, yet the difference is "significant". Both runs share seed, data order and
  initialisation, so their predictions correlate at 0.9998, and the paired test detects
  even negligible differences. We only interpret differences that are both significant
  and larger than the seed spread (about 0.001-0.005, `results/seeds.md`).
- **IDF weights and calibration are small but useful.** They cost nothing on STS-B, add
  about 0.014-0.028 PAWS AUC, and make the explanation more plausible (AUPRC 0.610 vs 0.581
  uniform and 0.589 uncalibrated; CIs overlap). Without calibration SICK improves slightly
  (+0.008), because SICK's score distribution differs from STS-B's and the calibration
  fitted on STS-B does not transfer perfectly.
- **The explanation's plausibility barely depends on the components** (AUPRC 0.58-0.61 for
  every variant, all far above random 0.26). It comes from the alignment structure itself:
  any variant that scores a pair as a sum of word matches flags the unmatched words. Even
  the soft-alignment model, useless on PAWS, still explains plausibly. **A plausible
  explanation does not imply a robust model.**
- **Pooling trades accuracy for word-order sensitivity.** Mean pooling (what MiniLM was
  pre-trained with) is best on STS-B and SICK. First-token and especially max pooling are
  much worse in-domain but better on PAWS (0.68 AUC for max). Pooling choices that keep
  more token-specific signal notice reordering, at a large cost in calibration.

## Error analysis

```bash
python -m src.error_analysis --config configs/error_analysis.yaml
```

An error is a STS-B test pair whose prediction (averaged over the 3 seeds) is more than 1
point from the gold score. Every pair gets rule-based phenomenon tags (negation in one
sentence, different numbers, one-word substitution, different proper names, length
mismatch, same words in another order). The 70 largest M3 errors are also labelled by hand
(`configs/error_labels.yaml`) with causes the rules cannot see. M3's exact explanation is
computed for every pair to see *why* it is wrong. Full tables: `results/error_analysis/error_analysis.md`.
All 364 M3 errors with tags and explanation statistics: `errors.csv`. Walk-through:
`notebooks/analysis.ipynb`.

| Model | Errors | Over-rated | Under-rated | Error rate: negation (53 pairs) | different numbers (266) | one-word swap (153) |
|---|---|---|---|---|---|---|
| GloVe SIF | 506 (37%) | 301 | 205 | 55% | 33% | 40% |
| Bi-encoder | 289 (21%) | 229 | 60 | 40% | 22% | 21% |
| Cross-encoder | 236 (17%) | 119 | 117 | 32% | 14% | 22% |
| M3 alignment | 364 (26%) | 328 | 36 | 36% | 33% | 28% |

![Error rate by phenomenon](results/figures/error_categories.png)

Hand labels of the 70 largest M3 errors (several labels per pair allowed): different action
19%, different participant or attribute 19%, shared sentence frame with different content
17% (typical of forum answers: "You should do it." / "You should prime it first."),
paraphrase missed 17% (the only under-rated group), extra or missing information 11%,
negation 10%, numbers 9%, antonyms 7% ("higher" / "lower"), questionable gold score 6%.

Observations:
- **M3's errors are over-ratings.** 90% of its errors score a pair too high. The over-rating
  is in the middle of the scale: for gold 2–3, M3 predicts 3.08 on average and gets 45% of
  pairs wrong. On near-paraphrases (gold 4–5) it has the fewest errors of all models (7%).
  The cross-encoder's errors are balanced (119 over, 117 under). Its advantage is calibration
  across the scale, not detecting paraphrases.
- **Negation is hard for every model.** Pairs where one sentence is negated have an error
  rate of 1.4–1.9× each model's base rate. Different numbers and one-word substitutions hurt
  M3 most among the neural models (33% and 28%). The cross-encoder handles numbers best
  (14%), since it compares the two sentences token by token in every layer.
- **M3 sees the difference but under-weights it.** In M3's exact explanation, over 90% of
  the content words that the two sentences do not share get a negative contribution, on
  errors as much as on correct pairs. On over-rated errors these words cost only −0.42 points
  in total, when the gold score asks for about 1.5 more. Because the score is a weighted
  *average* of token matches, one decisive word (`never`, `lower`, `Ghana`) among many
  well-matched words barely moves it. For "You should do it." / "You should never do it."
  `never` gets the most negative contribution (−0.30), and the score is still 3.9 (gold 1.0).
  This is the same mechanism as the PAWS failure: the explanation exposes an architectural
  limit directly. A possible fix is a separate penalty for unmatched content words.
- **Some reversals are not in any single word.** "It's not a good idea." vs "It's not just a
  good idea, it's an excellent idea." (gold 1.0, M3 4.4): every word of the first sentence
  has an exact match (alignment precision 0.89), and the reversal lives in the construction
  "not just … excellent". The cross-encoder fails on it too (4.4).
- **Errors are partly shared.** 117 pairs are wrong for all three neural models. Among the
  largest errors about 6% have a gold score we find doubtful (e.g. "Three sheep on a dirt road
  viewed from a passenger vehicle." / "… shot from a car." gold 2.2), a soft ceiling for any model.
- **The rules are a rough first pass.** On the 70 hand-labelled pairs the negation rule
  fires on 8 pairs, 5 of them confirmed by hand. The number rule fires on 15 but only 6 are
  really about numbers (e.g. "both" vs "two"). The rule tags give rates over all 1,378 pairs.
  The hand labels give the actual causes.

Case studies (largest error of each phenomenon, M3's exact explanation and occlusion for
all three models): `results/figures/explain_error_{negation,numbers,lexical_trap,paraphrase}.png`
and the matching `m3_matrix_error_*.png`.

![Negation case](results/figures/explain_error_negation.png)

## Demo

```bash
streamlit run app.py          # http://localhost:8501
```

A narrated walkthrough of the app (1:46) is in [`presentation/demo.mp4`](presentation/demo.mp4); it is
recorded automatically by `presentation/record_demo.py` and `presentation/build_demo_video.py`.

Type two sentences (or pick an example: paraphrase, negation, word order, numbers, antonym,
lexical trap, unrelated) and choose a model and an explanation method in the sidebar.

- **Score and explanation:** the 0-5 score with the STS-B guideline wording, the inference
  time, the number of parameters and the model size. Each word is coloured by its
  importance: blue raises the similarity, red lowers it (hover for the value). A table lists
  the most influential words. With M3 the page also shows the token alignment (best match,
  cosine, soft match and IDF weight per token, alignment precision / recall) and the
  interactive token-similarity heatmap.
- **Compare models:** the same pair scored by the three models.
- **About:** the main results and what to try.

Methods: M3's exact explanation (M3 only), occlusion, LIME, Integrated Gradients and attention
rollout. The sidebar repeats how each one did in the day-5 evaluation (attention rollout was
worse than random on faithfulness). Inputs are validated (empty, no letters, over 1,000
characters) and the error is shown instead of a score. Typical CPU times for a short pair: about
20 ms per score; explanations 20-40 ms (M3 exact, occlusion), 60-130 ms (Integrated Gradients)
and 0.2-0.5 s (LIME, slowest on the cross-encoder).

The demo uses the seed-42 checkpoints of the final models (`models/checkpoints/*-s42`,
not in git; `STS_CHECKPOINTS` points elsewhere). Logic that does not need Streamlit is in
`src/demo.py`; `tests/test_demo.py` also runs the app headless with Streamlit's `AppTest`.

Command-line scoring of one pair:

```bash
python -m src.inference --model models/checkpoints/m3_minilm-s42 \
    --s1 "A man is playing a guitar." --s2 "Someone is playing an instrument."
```

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project      # then open http://localhost:8501
```

The image (`python:3.11-slim`, CPU-only PyTorch) contains only the demo: the code, the
pinned `requirements-demo.txt` and the three seed-42 checkpoints (about 490 MB). A whitelist
`.dockerignore` keeps data, results and the other checkpoints out. The checkpoints must exist
locally before building, since they are not in git. The container runs as a non-root user,
works offline (`HF_HUB_OFFLINE=1`; tokenizers are stored with the checkpoints) and has a
health check on Streamlit's `/_stcore/health`.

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
│   ├── demo.py              # demo helpers: models offered, examples, word highlighting
│   ├── explain.py           # occlusion, LIME, Integrated Gradients, attention, M3 truth
│   ├── explain_plots.py     # word-importance and alignment-matrix figures
│   ├── explain_eval.py      # faithfulness (ERASER) and plausibility (e-SNLI)
│   ├── error_analysis.py    # error tags, M3 explanation diagnostics, case studies
│   └── report.py            # tuning, seeds, significance, robustness and ablation tables
├── notebooks/
│   ├── exploration.ipynb
│   └── analysis.ipynb       # error analysis walk-through
├── configs/
│   ├── config.yaml          # shared paths, seed, evaluation settings
│   ├── baseline.yaml
│   ├── neural.yaml
│   ├── final.yaml           # tuned M1b + M3, 3 seeds
│   ├── final_cross.yaml     # tuned M2, 3 seeds
│   ├── explain.yaml         # day-4 explanation experiment
│   ├── explain_eval.yaml    # day-5 faithfulness and plausibility
│   ├── error_analysis.yaml  # day-7 error analysis
│   ├── error_labels.yaml    # hand labels of the 70 largest M3 errors
│   ├── tuning/              # learning-rate grids (dev set only)
│   └── ablation/            # day-6 ablations and their explanation check
├── results/                 # metrics, significance tables, figures
├── tests/                   # pytest unit tests
├── report/                  # report source: report.md, references.bib, style.css, build.sh
├── report.pdf               # technical report
├── presentation/            # demo video, its recording scripts, and the video plan
├── app.py                   # Streamlit demo
├── Dockerfile               # demo image (CPU)
├── requirements.txt
├── requirements-demo.txt    # pinned, minimal dependencies of the image
└── README.md
```

Run the tests with `python -m pytest`.

## Report

The technical report ([`report.pdf`](report.pdf), 9 pages plus references) covers the
method, all experiments with significance tests, the ablations and a 3-page error
analysis. It is written in Markdown (`report/report.md`, bibliography in
`report/references.bib`) and built with pandoc and headless Chrome:

```bash
report/build.sh        # needs pandoc >= 3 and Google Chrome (set CHROME=... for Chromium)
```

## Future Work

- **Stop decisive words from being averaged away.** M3 notices the words that differ
  (93% of them get a negative contribution on its over-rated errors) but they cost only
  0.4 points when 1.5 are needed. A learned penalty for unmatched content words, or a
  min-style aggregation next to the mean, targets negation, antonyms and changed
  participants directly.
- **Teach word order.** Train or fine-tune on PAWS (or with word-swap augmentations) and add
  position-aware alignment features, since no model trained on STS-B alone separates
  PAWS non-paraphrases.
- **Phrase-level alignment.** Align parser chunks as in interpretable STS (Agirre et al.,
  2016) to explain constructions such as "not just ... excellent" that no single word carries.
- **A stronger cross-encoder.** Use a cross-encoder pre-trained on sentence pairs, check
  whether RQ1 still holds, and distil it into M3.
- **Human evaluation** of the explanations in the demo, instead of e-SNLI highlights as a
  proxy, and an extension to multilingual STS.

## References

- Arora, Liang & Ma (2017). A Simple but Tough-to-Beat Baseline for Sentence Embeddings. ICLR.
- Camburu et al. (2018). e-SNLI: Natural Language Inference with Natural Language Explanations. NeurIPS.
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
- Agirre et al. (2012). SemEval-2012 Task 6: A Pilot on Semantic Textual Similarity. *SEM.
- Agirre et al. (2016). SemEval-2016 Task 2: Interpretable Semantic Textual Similarity. SemEval.
- Holm (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics.
- Jacovi & Goldberg (2020). Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness? ACL.
- Kusner et al. (2015). From Word Embeddings to Document Distances. ICML.
- Sultan, Bethard & Sumner (2014). Back to Basics for Monolingual Alignment. TACL.
- Wiegreffe & Pinter (2019). Attention is not not Explanation. EMNLP.
