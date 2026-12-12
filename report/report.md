---
title: "Explainable Semantic Textual Similarity: Accurate Scores with Faithful Word-Level Explanations"
author: "Ylias — CentraleSupélec, NLP final project (option 6)"
date: "December 2026"
---

::: abstract
**Abstract.** Neural models now reach high correlations on Semantic Textual Similarity (STS),
but they do not say which words make two sentences similar or different. We compare three
families of models on STS-B: lexical and static-embedding baselines, a bi-encoder and a
cross-encoder, and an alignment model (M3) whose score is an IDF-weighted average of soft
word-to-word matches, so that each word's contribution to the score is exact. Over three seeds, M3 matches
the bi-encoder and the cross-encoder on the STS-B test set (Pearson 0.859 for all three, no
significant difference after Holm correction) and is the most sensitive to word order on PAWS
(ROC-AUC 0.651 vs 0.603 and 0.521). We then evaluate four post-hoc explanation methods
(occlusion, LIME, Integrated Gradients, attention rollout) for faithfulness (ERASER) and
plausibility (e-SNLI highlights), using M3's exact contributions as ground truth. M3's
built-in explanation is the only one that is good on every criterion: it is as faithful as the
best perturbation method, as plausible as the best method (AUPRC 0.61 vs 0.26 for random) and
the cheapest. Attention rollout is worse than random. Six ablations show that fine-tuning and
a sharp alignment matter most. An analysis of 364 errors, 70 of them labelled by hand, shows
that M3 *notices* the words that differ (93% get a negative contribution) but under-weights
them, which explains its main failure modes: negation, antonyms and one-word substitutions.
:::

# 1 Introduction

Semantic Textual Similarity (STS) asks how close two sentences are in meaning, on a scale
from 0 (unrelated) to 5 (equivalent) [@cer2017]. It underlies search, duplicate detection,
plagiarism checking and paraphrase mining. Fine-tuned transformers now correlate at about
0.86–0.90 with human judgements on the STS Benchmark (STS-B), but they give a single number.
A user who sees "4.2 / 5" for *"You should do it."* / *"You should never do it."* cannot tell
whether the model noticed *never*. Without explanations, failures like this are hard to
debug and the scores are hard to trust.

Two routes lead to explanations. **Post-hoc** methods (LIME, Integrated Gradients, occlusion,
attention maps) are applied to a black-box model after training. They are general, but
nothing guarantees that they reflect what the model actually computed [@jacovi2020]. Models
that are **explainable by design** compute the score from an interpretable structure, here a
word alignment, so the explanation is exact. They may cost accuracy.

We study both routes on the same data and evaluate the explanations with the same metrics.
Our research questions are:

- **RQ1** How much accuracy does a black-box model (bi- or cross-encoder) gain over an
  explainable-by-design alignment model?
- **RQ2** Are post-hoc explanations as faithful and as plausible as the by-design alignment?
- **RQ3** Which phenomena (negation, word order, numbers…) break the models, and do the
  explanations reveal why?

Our contributions are: (i) an alignment model, M3, whose word contributions sum exactly
to its uncalibrated score, and which matches the black-box models on STS-B (§5.2);
(ii) a check of post-hoc methods against M3's exact contributions, together with the ERASER faithfulness and e-SNLI
plausibility metrics (§5.3); (iii) six ablations with multiple-comparison-corrected tests
(§5.5); (iv) an error analysis that combines phenomenon tags, hand labels and M3's
explanations (§6); and (v) an interactive demo that shows every model and explanation
method side by side.

# 2 Related work

**STS and sentence encoders.** The SemEval STS tasks [@agirre2012; @cer2017] defined the
0–5 scale; STS-B is the standard benchmark built from them. Lexical overlap and averaged
word vectors [@pennington2014] are strong unsupervised baselines, especially with SIF
weighting and removal of the common component [@arora2017]. BERT [@devlin2019] and RoBERTa
[@liu2019] made the *cross-encoder* (both sentences in one input) the most accurate
architecture. Sentence-BERT [@reimers2019] showed that a siamese *bi-encoder* with mean
pooling is nearly as good and far cheaper at retrieval time. Distilled encoders such as
DistilRoBERTa [@sanh2019] and MiniLM [@wang2020] make both practical on a CPU.

**Alignment-based similarity.** Before transformers, top STS systems aligned words across
the two sentences and scored the proportion of aligned content [@sultan2014]. Word Mover's
Distance [@kusner2015] computes a transport cost between word vectors. BERTScore
[@zhang2020] matches contextual token embeddings greedily, weighted by IDF, and reports
precision, recall and F1. M3 is a trainable, calibrated BERTScore with a soft maximum. The
*interpretable STS* task [@agirre2016] asked systems to align chunks and label each
alignment, which is close to our goal but needs chunk annotations that STS-B lacks.

**Post-hoc explanations.** Occlusion (erasure) measures the change in output when a word is
removed [@li2016]. LIME fits a local linear model on random perturbations [@ribeiro2016].
Integrated Gradients integrates gradients from a baseline input and satisfies completeness
[@sundararajan2017]. Attention rollout propagates attention through layers [@abnar2020].
Whether attention is an explanation is disputed [@jain2019; @wiegreffe2019].

**Evaluating explanations.** Jacovi and Goldberg [-@jacovi2020] separate *faithfulness*
(does the explanation reflect the model's reasoning?) from *plausibility* (does it convince a
human?). ERASER [@deyoung2020] measures faithfulness by deleting the top words
(comprehensiveness) or keeping only them (sufficiency). It also provides human rationales,
including those of e-SNLI [@camburu2018], where annotators highlighted the words that
justify an entailment label. We use these highlights for plausibility.

**Robustness.** SICK [@marelli2014] tests transfer to a different style and gives an
entailment label for each pair. PAWS [@zhang2019] pairs sentences that share almost all their
words but differ in meaning through word order, which bag-of-words models cannot detect.

# 3 Data

| Dataset | Use | Train | Dev | Test | Label |
|---|---|---|---|---|---|
| STS-B [@cer2017] | training, main test | 5,706 | 1,498 | 1,378 | similarity 0–5 |
| SICK-R [@marelli2014] | cross-dataset test | 4,439 | 495 | 4,906 | relatedness 1–5 → 0–5 |
| PAWS [@zhang2019] | word-order robustness | 49,349 | 7,994 | 7,982 | paraphrase yes / no |
| e-SNLI, ERASER [@deyoung2020] | explanation plausibility | – | – | 200 used | human highlights |

: Table 1. Datasets (pairs after cleaning). Only the STS-B training set is used for training.

All sets are downloaded from the Hugging Face Hub as Parquet files. Preprocessing applies
Unicode NFKC normalisation and whitespace collapsing, detokenises PAWS (`"Paris , France"` →
`"Paris, France"`), and drops empty and duplicate pairs. SICK scores are rescaled with
$(s-1)\cdot 5/4$. No single mirror provides both SICK's official split and its relatedness
scores, so the two are joined on the normalised sentence pair. All 9,840 pairs match.
STS-B keeps its genre (news, image captions, forum posts) for the error analysis.

STS-B scores are spread over the whole scale (mean 2.7 on train, 2.6 on test). Word overlap already correlates
with the score (Jaccard r = 0.57 on test), which is why lexical baselines are not trivial.
PAWS pairs share about 89% of their words whatever their label, so overlap carries no signal
there.

# 4 Methods

## 4.1 Baselines

**B0** Jaccard similarity of word sets and TF-IDF (1–2-gram) cosine. **B1** Averaged GloVe
300d vectors [@pennington2014], plain and SIF-weighted with the first principal component
removed [@arora2017]. A linear map from similarity to the 0–5 scale is fitted on STS-B
training data so that mean absolute error and error thresholds are meaningful.

## 4.2 Bi-encoder (M1) and cross-encoder (M2)

**M1** encodes each sentence separately with the same transformer, averages its token vectors
(mean pooling) and scores the pair by the cosine of the two vectors. M1a uses DistilRoBERTa
(82M parameters) and M1b all-MiniLM-L6-v2 (23M), which was already trained on sentence pairs.
**M2** encodes the pair jointly (`<s> s1 </s></s> s2 </s>`) with DistilRoBERTa and maps the
first token through a `Linear–Tanh–Linear` head and a sigmoid. M1a and M2 share their
backbone, so their difference isolates the architecture.

## 4.3 Alignment model (M3), explainable by design

M3 uses the MiniLM encoder of M1b, but compares the two sentences token by token. Let
$a_1..a_n$ and $b_1..b_m$ be the contextual token vectors of the two sentences.

1. Similarity matrix: $S_{ij} = \cos(a_i, b_j)$.
2. Soft match of each token: $m_i = \sum_j \mathrm{softmax}_j(S_{ij}/\tau)\, S_{ij}$, a
   differentiable maximum. The temperature $\tau$ is learned (initial value 0.05).
3. Coverage: $P = \sum_i w_i m_i / \sum_i w_i$ (how well A is covered by B) and likewise $R$
   for B, with token weights $w$ given by IDF on the training sentences. Special and
   padding tokens get weight 0.
4. Score: $\text{raw} = (P+R)/2$ and $\hat y = 5\,\sigma(\alpha(\text{raw}-\beta))$.

Since $P$ and $R$ are weighted means, the raw score splits into per-token terms. The signed
contribution of token $a_i$ is $c_i = \tfrac12 w_i(m_i - P)/\sum_k w_k$, multiplied by the
slope of the calibration at the predicted score, $5\alpha\hat s(1-\hat s)$. A positive
$c_i$ means that the token is better matched than the sentence average and pushes the score up.
The terms sum exactly to the uncalibrated score (checked to $10^{-6}$ in the tests), and the
calibration is monotonic. The explanation therefore describes what the model computed, not
an approximation. $\alpha$ and $\beta$ are initialised by a least-squares fit of
$\mathrm{logit}(y/5)$ on raw over 1,000 training pairs.

## 4.4 Training and tuning

All neural models minimise the mean squared error on $y/5$ with AdamW (learning rate 2e-5,
weight decay 0.01 except on biases and LayerNorm, batch 16). Training lasts 4 epochs with a
linear warm-up over 10% of the steps, linear decay and gradient clipping at 1.0. These are
the Sentence-BERT defaults [@reimers2019]. M3's own parameters ($\tau, \alpha, \beta$) use a
learning rate of 1e-3. We keep the epoch with the best dev Spearman (patience 2).
Hyperparameters are chosen on the dev set only. M1b and M3 are insensitive to the learning
rate (1e-5 / 2e-5 / 5e-5 within 0.003 dev Spearman) and keep 2e-5. M2 improves from
0.879 to 0.885 with 4e-5 and up to 6 epochs. Final models are trained with seeds 42, 43 and
44 on a CPU (PyTorch 2.15, Transformers 5.27). The code is organised in data, model,
training, evaluation and explanation modules with unit tests (88 tests), and all
experiments are driven by YAML configs.

## 4.5 Explanation methods

All methods output one signed importance per **word** (subword scores are summed), so that
models with different tokenisers and the human highlights are compared on the same units.
Positive means "makes the pair more similar".

- **Occlusion** [@li2016]: score of the pair minus the score with the word deleted.
- **LIME** [@ribeiro2016]: 300 random word deletions over both sentences, a cosine kernel
  of width 0.25, and a weighted ridge regression.
- **Integrated Gradients (IG)** [@sundararajan2017]: 32 steps from a baseline where every
  token embedding except the special tokens is replaced by `[PAD]`.
- **Attention rollout** [@abnar2020]: attention multiplied through the layers, heads
  averaged, residual connection added. It is unsigned.
- **M3 alignment**: the exact contributions $c_i$ (M3 only).

## 4.6 Evaluation protocol

Accuracy is measured with Pearson and Spearman correlation (STS-B, SICK), MAE and RMSE, and
ROC-AUC on PAWS (paraphrase vs not). Every metric has a 95% bootstrap confidence interval
(1,000 resamples). Models are compared with paired bootstrap tests on the same pairs
[@koehn2004], and families of tests are corrected with the Holm method [@holm1979].

**Faithfulness** [ERASER, @deyoung2020] is measured on 100 random STS-B test pairs.
Words are ranked by importance, and we delete the top 10/20/30/50% (*comprehensiveness*:
score drop, higher is better) or keep only them (*sufficiency*: score drop, lower is
better). Both are averaged over the four cut-offs (AOPC). Three random rankings give the
reference. **Plausibility** is measured on 200 e-SNLI test pairs (100 contradictions,
100 neutral) whose highlights mark the words that make the sentences differ. About 15% of
the words are highlighted. We ask whether the words a method says *lower* similarity are the
highlighted ones (AUPRC and R-precision; random AUPRC = 0.261).

# 5 Experiments

## 5.1 Baselines

| Model | STS-B dev r | STS-B test r [95% CI] | SICK test r | PAWS AUC |
|---|---|---|---|---|
| Jaccard | 0.645 | 0.568 [0.532, 0.601] | 0.583 | 0.503 |
| TF-IDF | 0.669 | 0.580 [0.543, 0.617] | 0.594 | 0.528 |
| GloVe average | 0.548 | 0.466 [0.422, 0.508] | 0.632 | 0.480 |
| GloVe SIF | **0.757** | **0.665** [0.632, 0.694] | **0.684** | 0.484 |

: Table 2. Baselines (Pearson; PAWS: ROC-AUC).

SIF weighting gains 0.20 r over plain averaging (p < 0.001): down-weighting frequent
words matters more than the vectors themselves. All bag-of-words baselines are at chance
on PAWS (0.48–0.53).

## 5.2 Neural models (RQ1)

| Model | Params | STS-B dev | STS-B test | SICK test | PAWS AUC | ms / pair |
|---|---|---|---|---|---|---|
| M1b bi-encoder, MiniLM | 23M | **0.898** ± .001 | **0.860** ± .002 | **0.839** ± .001 | 0.603 ± .007 | 2.4 |
| M2 cross-encoder, DistilRoBERTa | 82M | 0.887 ± .003 | 0.859 ± .005 | 0.787 ± .005 | 0.521 ± .005 | 7.2 |
| M3 alignment, MiniLM | 23M | 0.888 ± .001 | 0.859 ± .001 | 0.827 ± .001 | **0.651** ± .004 | 2.6 |
| M1a bi-encoder, DistilRoBERTa (1 seed) | 82M | 0.879 | 0.849 | 0.810 | 0.587 | 6.6 |

: Table 3. Neural models, Pearson (PAWS: ROC-AUC), mean ± standard deviation over 3 seeds. Inference time on a CPU, batch 64.

| Comparison (seed 42) | STS-B test Δr | SICK test Δr | PAWS ΔAUC |
|---|---|---|---|
| Bi-encoder − GloVe SIF | +0.195\* | +0.154\* | +0.115\* |
| Bi-encoder − cross-encoder | +0.004 | +0.046\* | +0.077\* |
| Bi-encoder − M3 | +0.001 | +0.011\* | −0.051\* |
| Cross-encoder − M3 | −0.003 | −0.035\* | −0.129\* |

: Table 4. Paired bootstrap tests, 18 comparisons in total. \* = significant after Holm correction (adjusted p ≤ 0.018).

Every neural model beats the best baseline by about 0.19 r. **On STS-B the three tuned
models cannot be told apart** (pairwise p > 0.6), so in this setting interpretability by design costs nothing
in accuracy, size or speed (RQ1). Out of domain the order is clear: the bi-encoder transfers
best to SICK, M3 is best on PAWS, and the cross-encoder is last on both. The usual advantage
of the cross-encoder does not appear, even after tuning. Its backbone is a general-purpose
encoder, while MiniLM was already trained on a billion sentence pairs, and 5.7k pairs are
few for learning a joint head from scratch. M3 ranks pairs as well as the bi-encoder (dev
Spearman 0.894 vs 0.895) but its Pearson is 0.01 lower: the sigmoid compresses the ends of
the scale.

## 5.3 Explanations (RQ2)

**Recovering a known truth.** We apply the post-hoc methods to M3 and compare their output
with M3's exact contributions (Table 5). Occlusion recovers the truth best and is cheap.
LIME is close but ten times slower. IG is weaker: with a `[PAD]` baseline the two inputs
are identical and already score about 5, so IG explains the distance from "identical"
rather than from "unrelated". Attention rollout is uncorrelated with the truth.

| Method applied to M3 | Spearman with exact contributions [95% CI] | Same most-negative word | ms / pair |
|---|---|---|---|
| Occlusion | **0.733** [0.702, 0.764] | **63%** | 36 |
| LIME | 0.711 [0.666, 0.749] | 54% | 343 |
| Integrated Gradients | 0.575 [0.526, 0.624] | 50% | 87 |
| Attention rollout | −0.019 [−0.071, 0.032] | n/a (unsigned) | 26 |

: Table 5. Post-hoc methods against M3's exact explanation (100 STS-B test pairs).

| Method | Bi-enc. comp.↑ / suff.↓ | Cross-enc. comp.↑ / suff.↓ | M3 comp.↑ / suff.↓ | AUPRC bi / cross / M3 |
|---|---|---|---|---|
| M3 alignment | – | – | 1.85 / −0.63 | – / – / **0.610** |
| Occlusion | 1.56 / −0.59 | 1.50 / −0.38 | 1.84 / −0.53 | 0.525 / **0.457** / 0.563 |
| LIME | 1.69 / **−0.80** | **1.67** / **−0.54** | 1.88 / **−0.87** | 0.469 / 0.439 / 0.513 |
| Integrated Gradients | **1.92** / 1.18 | 1.56 / −0.12 | **2.19** / 1.24 | **0.612** / 0.347 / **0.613** |
| Attention rollout | 0.55 / 0.52 | 0.36 / 1.20 | 0.62 / 0.92 | 0.295 / 0.339 / 0.301 |
| *Random* | *0.85 / 1.59* | *0.90 / 1.79* | *0.95 / 2.20* | *0.261* |

: Table 6. Faithfulness (ERASER AOPC in STS points, 100 STS-B pairs) and plausibility (e-SNLI AUPRC, 200 pairs). Negative sufficiency: keeping only the top words scores *higher* than the full pair, because the words that were left out made the sentences differ.

**M3's built-in explanation is the only one that is good on every criterion**: it is exact
by construction, as faithful as the best perturbation methods (confidence intervals
overlap occlusion and LIME), as plausible as the best method (AUPRC 0.61) and the cheapest
(12 ms per pair). **No post-hoc method wins everywhere.** LIME has the best sufficiency but is
the least plausible of the signed methods and the slowest. IG is the most plausible on the
siamese models and has the highest comprehensiveness, but its sufficiency is close to random.
Its words matter when removed but are not enough on their own, which matches the baseline
problem above. **The cross-encoder is the hardest to explain**: every method is less
plausible on it (best AUPRC 0.46 vs 0.61), consistent with its entangled joint encoding.
**Attention rollout fails both tests.** Its top words are less important than random ones,
in line with Jain and Wallace [-@jain2019].

On clear cases occlusion names the deciding word for all three models: *not* in a negation
pair, *Three* vs *Two* in a number pair. Word order is the exception. *"The dog chased the
cat"* / *"The cat chased the dog"* scores 4.95 (bi), 4.46 (cross) and 4.78 (M3), and no
method can blame a word, because every word has an exact twin. M3's similarity matrix shows
each word aligned with itself regardless of its role.

## 5.4 Robustness

| Model | STS-B r captions / news / forum | SICK r on contradictions | SICK bias on contradictions | PAWS fooled |
|---|---|---|---|---|
| GloVe SIF | 0.766 / 0.666 / 0.462 | 0.213 | +0.39 | 79% |
| Bi-encoder | **0.922** / 0.842 / 0.737 | 0.173 | +0.40 | 99% |
| Cross-encoder | 0.916 / **0.864** / 0.738 | 0.202 | +0.71 | 96% |
| M3 | 0.917 / 0.839 / **0.756** | 0.195 | +0.92 | 100% |

: Table 7. Subgroups. *Bias* = mean (prediction − gold) in STS points. *Fooled* = share of PAWS non-paraphrases scored ≥ 4.

Forum posts are the hardest genre for every model. **Contradictions are over-rated by every
model** (+0.4 to +0.9), M3 the most: a contradiction usually differs by one word while every
other word aligns perfectly. **PAWS fools every model**: 96–100% of non-paraphrases are
scored ≥ 4. M3's better AUC comes from slightly better ranking, not from separating the classes.
Training on STS-B alone does not teach word order.

## 5.5 Ablations

Each run changes one component and is compared with the full model trained with the same
seed. The last column re-runs the plausibility test on M3's own explanation.

| Ablation | STS-B r (Δ) | SICK r (Δ) | PAWS AUC (Δ) | Expl. AUPRC |
|---|---|---|---|---|
| **Full M3** (IDF, learned τ, calibration, fine-tuned) | 0.858 | 0.827 | 0.651 | 0.610 |
| A1 Uniform word weights (no IDF) | 0.858 (+.000) | 0.830 (+.003\*) | 0.636 (−.014\*) | 0.581 |
| A2 Learned word weights | 0.862 (+.004) | 0.827 (+.001) | 0.637 (−.014\*) | 0.599 |
| A3 Hard alignment (τ = 0.01) | 0.857 (−.001\*) | 0.827 (+.000\*) | 0.659 (+.008\*) | 0.610 |
| A4 Very soft alignment (τ = 0.5) | 0.839 (**−.019\***) | 0.828 (+.001) | 0.542 (**−.108\***) | 0.612 |
| A5 No calibration | 0.857 (−.001) | 0.834 (+.008\*) | 0.623 (−.028\*) | 0.589 |
| A6 Frozen encoder | 0.836 (**−.022\***) | 0.797 (**−.029\***) | 0.626 (−.025\*) | 0.597 |
| **Full bi-encoder** (mean pooling) | 0.860 | 0.838 | 0.600 | – |
| A7 First-token pooling | 0.838 (−.022\*) | 0.832 (−.005\*) | 0.640 (+.041\*) | – |
| A8 Max pooling | 0.726 (**−.133\***) | 0.652 (**−.185\***) | 0.682 (+.082\*) | – |

: Table 8. Ablations (seed 42). \* = significant after Holm correction over 24 tests.

**Fine-tuning matters most**: a frozen MiniLM with only τ and the calibration trained (a
calibrated BERTScore) loses 0.02–0.03 everywhere. **A sharp alignment is essential for word
order**: with τ = 0.5 each word is compared with a blur of the other sentence, and PAWS
drops to near chance. The learned τ settles at 0.047 in all seeds, and a hard maximum gives
almost the same model. IDF and the calibration are small but useful on PAWS and for
plausibility. **Statistical is not practical significance**: A3 differs by 0.001 r and is
"significant", because both runs share seed and data order (their predictions correlate at
0.9998). We only interpret differences larger than the seed spread (0.001–0.005). Finally,
**plausibility barely depends on the components** (AUPRC 0.58–0.61): it comes from the
alignment structure itself. Even A4, useless on PAWS, explains plausibly. A plausible
explanation does not imply a robust model.

# 6 Error analysis

## 6.1 Protocol

An **error** is an STS-B test pair whose prediction, averaged over the three seeds, is more
than one point from the gold score. This gives **364 errors for M3** (26% of 1,378 pairs),
289 for the bi-encoder, 236 for the cross-encoder and 506 for GloVe SIF. We categorise errors
in three complementary ways:

1. **Rule-based phenomenon tags** on all 1,378 pairs: negation in exactly one sentence,
   different numbers, one-word substitution, different proper names, a length ratio above 2,
   and the same words in another order. Errors with no tag are split into *lexical traps*
   (word overlap ≥ 0.5 and over-rated) and *missed paraphrases* (overlap < 0.25 and under-rated).
   The tags give error **rates** per phenomenon and can be compared across models.
2. **Hand labels** of the 70 largest M3 errors with eleven causes that rules cannot see
   (different action, different participant, shared frame with different content…), several
   per pair if needed.
3. **M3's exact explanation** for every pair. We measure whether the content words that the
   two sentences do *not* share receive negative contributions ("noticed"), and how much
   they cost in total.

## 6.2 Quantitative breakdown

| Model | Errors | Over- / under-rated | Gold 0–1 | Gold 2–3 | Gold 4–5 | Captions / news / forum |
|---|---|---|---|---|---|---|
| GloVe SIF | 506 (37%) | 301 / 205 | 47% | 27% | 48% | 33% / 27% / 64% |
| Bi-encoder | 289 (21%) | 229 / 60 | 26% | 27% | 12% | 13% / 19% / 43% |
| Cross-encoder | 236 (17%) | 119 / 117 | 14% | 19% | 20% | 12% / 10% / 44% |
| M3 | 364 (26%) | **328 / 36** | 20% | **45%** | **7%** | 21% / 28% / 37% |

: Table 9. Errors per model, error rate by gold-score bin and by genre.

M3's errors are almost all **over-ratings** (90%; mean signed error +1.19). They concentrate in the
middle of the scale: for gold 2–3 M3 predicts 3.08 on average and gets 45% wrong. On
near-paraphrases (gold 4–5) it has the fewest errors of all models (7%). The cross-encoder's
errors are balanced (119 over, 117 under), so its advantage is calibration across the scale. Errors are
partly shared: 117 pairs are wrong for all three neural models, 113 only for M3 and 84 only
for the cross-encoder.

| Phenomenon (rule tag) | Pairs | Share of M3 errors | GloVe SIF | Bi-enc. | Cross-enc. | M3 |
|---|---|---|---|---|---|---|
| *All test pairs* | 1,378 | 100% | 37% | 21% | 17% | 26% |
| Negation in one sentence | 53 | 5% | 55% | 40% | 32% | 36% |
| Different numbers | 266 | 24% | 33% | 22% | **14%** | 33% |
| One-word substitution | 153 | 12% | 40% | 21% | 22% | 28% |
| Different proper names | 381 | 28% | 31% | 22% | **13%** | 27% |
| Length mismatch (×2) | 68 | 5% | 51% | 26% | 18% | 29% |

: Table 10. Error rate per phenomenon (share of the tagged pairs that the model gets wrong).

![Error rate by phenomenon and model (rule-based tags).](../results/figures/error_categories.png){width=82%}

**Negation** raises every model's error rate to 1.4–1.9 times its base rate. **Different
numbers and names** hurt M3 and the bi-encoder much more than the cross-encoder (33% vs 14% for
numbers), which compares the two sentences token by token in every layer. Among M3's errors,
30% are lexical traps and only 4% missed paraphrases (15% for the cross-encoder).

| Hand-labelled cause (70 largest M3 errors) | Pairs | Mean signed error |
|---|---|---|
| Different action | 13 (19%) | +2.19 |
| Different participant or attribute | 13 (19%) | +2.13 |
| Shared frame, different content | 12 (17%) | +2.23 |
| Paraphrase missed | 12 (17%) | −2.31 |
| Extra or missing information | 8 (11%) | +1.65 |
| Negation / polarity | 7 (10%) | +2.66 |
| Same topic, different claim | 7 (10%) | +2.10 |
| Numbers | 6 (9%) | +1.95 |
| Antonym | 5 (7%) | +2.16 |
| Questionable gold | 4 (6%) | −0.47 |

: Table 11. Causes of the largest M3 errors (several per pair allowed).

The hand labels show that most large errors are **one changed slot in a shared frame**: the
action (*"Someone is on a blanket."* / *"The person is making a blanket."*, gold 1.4, M3
4.6), a participant (*"France 0-0 Germany"* / *"Germany 0-0 Ghana"*) or the content of a
forum template (*"You will want to clean the area first."* / *"You will also want to remove
the seeds."*, gold 0.0, M3 2.5). The rules are a rough first pass. On these 70 pairs the
negation rule fires 8 times and is confirmed 5 times. The number rule fires 15 times but
only 6 errors are really about numbers (e.g. *both* vs *two*).

## 6.3 What M3's explanations reveal

| M3 pairs | n | Different words noticed | Their total cost | Gold − prediction |
|---|---|---|---|---|
| Correct | 1,014 | 88% | −0.31 | −0.21 |
| Over-rated errors | 328 | 93% | −0.42 | −1.51 |
| Under-rated errors | 36 | 92% | −0.40 | +1.67 |

: Table 12. Content words present in only one sentence, as seen by M3's exact explanation.

This is the central finding for RQ3. **M3 sees the difference but under-weights it.** On
over-rated errors 93% of the differing content words get a negative contribution, more
than on correct pairs, but together they cost only 0.42 points when the gold score asks for
1.5. Because the score is a weighted *average* of token matches, one decisive word among
many well-matched ones barely moves it. Figure 2 shows the clearest case. In the matrix of
the day-4 negation pair (Figure 3), *not* has no good match, but it is one column out of
eight.

![Case study: "Yes, you have to file a tax return in Canada." / "You are not required to file a tax return in Canada if you have no taxable income." (gold 1.0). Blue raises, red lowers the similarity. M3 (exact) marks *Yes*, *not*, *no*, *required* and *income* as differing, yet scores 4.16. The cross-encoder's occlusion puts the most weight on *not* and scores lowest (2.87).](figures/case_negation.png){width=92%}

::: {.figrow}
![M3's token similarity matrix for "A man is playing a guitar." / "A man is not playing a guitar."; white boxes mark each row's best match. *not* (column 4) matches nothing, but the score is still 3.98.](../results/figures/m3_matrix_negation.png){width=40%}

![M3's token similarity matrix for "The dog chased the cat." / "The cat chased the dog.". Every word aligns with its twin, so no word looks different and the score is 4.78.](../results/figures/m3_matrix_word_order.png){width=40%}
:::

## 6.4 Qualitative analysis of failure modes

**Polarity and antonyms.** *"You should do it."* / *"You should never do it."* (gold 1.0, M3
3.85): *never* gets M3's most negative contribution (−0.30), but four other words match
perfectly. *"KL shares higher at mid-afternoon"* / *"KL shares lower at mid-morning"* (gold
1.6, M3 4.2): *higher* and *lower* are close in embedding space because they occur in the
same contexts. On the 53 negation pairs the negation word costs −0.15 on average when M3 is
wrong and −0.07 when it is right, so stronger penalties do help when the model applies them.

**Reversals with no single culprit.** *"It's not a good idea."* vs *"It's not just a good
idea, it's an excellent idea."* (gold 1.0, M3 4.4). Every word of the first sentence has an
exact match (precision 0.89), and the reversal lives in the construction *not just …
excellent*. The cross-encoder also fails (4.4). Word-order changes (PAWS, §5.4) belong to the
same family: the meaning changes through structure, not through vocabulary, and a word-level
explanation has nothing to point at.

**Missed paraphrases** (17% of the hand-labelled errors, the only under-rated group). *"There
are two things to consider:"* / *"There are two possible causes for this:"* (gold 4.0, M3 0.7)
share few content words. Several of these golds are themselves debatable. Forum answers
such as *"You may have to experiment and find what you like."* / *"You have to find out what
works for you."* (gold 5.0) need pragmatic inference that word matching cannot provide.

**Annotation noise.** About 6% of the largest errors have a gold score that we find doubtful,
e.g. *"Three sheep on a dirt road viewed from a passenger vehicle."* / *"… shot from a car."*
(gold 2.2, M3 4.5). This puts a soft ceiling on any model.

**Summary of failure modes.** (i) M3 dilutes a decisive word in an average: negation,
antonyms, a changed participant or action. Its explanation shows the word but the score
ignores it. (ii) Structural meaning changes (word order, constructions) are invisible to any
word-level model and explanation. (iii) Low-overlap paraphrases are under-rated. (iv) Some
gold scores are noisy. Failure (i) suggests a direct fix: a separate, learned penalty for
unmatched content words instead of a pure average (§8).

# 7 Discussion

**Insights.** (1) On STS-B an explainable-by-design model is as accurate as black-box
encoders of the same size, so accuracy does not have to be traded for faithfulness. (2)
Post-hoc explanations disagree with each other (occlusion–IG ρ = 0.43 on the bi-encoder) and
with the truth when the truth is known. Occlusion is the best default, and attention rollout should
not be shown to users as an explanation. (3) Plausibility and faithfulness are different
properties: IG is plausible but insufficient, and the soft-alignment ablation is plausible
but not robust. (4) The by-design explanation was directly useful for debugging. It
pointed to the averaging mechanism behind M3's main failure mode, which no aggregate metric
showed.

**Limitations.** All models are trained on STS-B only, with three seeds. Explanations are
evaluated on 100 STS-B and 200 e-SNLI pairs. e-SNLI highlights are a proxy: they explain
entailment labels, not similarity scores, and we did not run a human evaluation of our own.
M3's explanation is exact for the uncalibrated score; the calibration is monotonic but
nonlinear, so contributions are scaled by a local slope. Explanations are word-level: we did
not implement phrase-level alignment, which the reversal examples would need. The phenomenon
tags are heuristics with limited precision (§6.2). The cross-encoder used a general-purpose
backbone, so a cross-encoder pre-trained on sentence pairs might change the RQ1 conclusion.

**Ethical considerations.** Similarity scores are used to flag plagiarism or duplicate
content, where false positives harm people. Our models over-rate pairs with shared wording
and reversed meaning, so they should not be used for such decisions without human review.
Explanations can create **unwarranted trust**. A plausible highlight can accompany a wrong
score (Figure 2), and a post-hoc highlight may not reflect the model at all (attention). The
demo therefore shows each method's measured faithfulness. STS-B and SICK are English
only and drawn from news, captions and forums, so performance on other languages, dialects
or domains is unknown. The pre-trained encoders also inherit the biases of their web-scale
training data. On the cost side, every model here was trained on a laptop CPU.

# 8 Conclusion and future work

We compared lexical baselines, a bi-encoder, a cross-encoder and an alignment model with an
exact word-level explanation on STS-B, SICK and PAWS. The alignment model matches the black
boxes in accuracy (RQ1). Its explanation is the only one that is exact, faithful, plausible
and cheap at the same time, while the post-hoc methods trade these properties against each other and attention fails
(RQ2). Negation, antonyms, changed participants and word order break all models. The exact
explanation shows that M3 notices the differing words but averages them away (RQ3).

With more time we would: (i) add a learned penalty for unmatched content words, or a
*min*-style aggregation, to stop decisive words from being diluted; (ii) train on PAWS or
with word-order augmentations, and add position-aware alignment features; (iii) align at the phrase level, using parser chunks as in interpretable STS [@agirre2016], to explain
constructions such as *not just … excellent*; (iv) use a cross-encoder pre-trained on
sentence pairs and distil it into M3; (v) run a small human evaluation of the explanations
in the demo; and (vi) extend to multilingual STS.

# References

::: {#refs}
:::

# Appendix A. Reproducibility and demo

All code, configurations, result tables and figures are in the repository; the README lists
one command per experiment. The full error tables, including the 30 largest M3 errors with
their tags and hand labels, are in `results/error_analysis/error_analysis.md`. All 364 M3
errors with explanation statistics are in `errors.csv`, and the walk-through is in
`notebooks/analysis.ipynb`. The Streamlit demo (`app.py`, also packaged as a Docker image)
scores a pair with any of the three models in about 20 ms on a CPU. It colours each word by
the chosen explanation method, shows M3's alignment table and similarity heatmap, and
compares the three models side by side.
