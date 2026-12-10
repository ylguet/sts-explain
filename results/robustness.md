## STS-B test by genre (Pearson)

| Model | seeds | captions | forum | news |
|---|---|---|---|---|
| glove_avg | 1 | 0.542 | 0.328 | 0.596 |
| glove_sif | 1 | 0.766 | 0.462 | 0.666 |
| jaccard | 1 | 0.560 | 0.528 | 0.672 |
| tfidf | 1 | 0.638 | 0.401 | 0.635 |
| bi_minilm | 3 | 0.922 | 0.737 | 0.842 |
| m3_minilm | 3 | 0.917 | 0.756 | 0.839 |
| cross_distilroberta | 3 | 0.916 | 0.738 | 0.864 |

## SICK test by entailment label

Pearson within each label, and mean signed error (prediction − gold, STS points): a positive bias means the model rates those pairs as more similar than humans do.

| Model | seeds | r entailment | r neutral | r contradiction | bias entailment | bias neutral | bias contradiction |
|---|---|---|---|---|---|---|---|
| glove_avg | 1 | 0.388 | 0.614 | 0.151 | -1.17 | +0.30 | +0.08 |
| glove_sif | 1 | 0.505 | 0.670 | 0.213 | -1.08 | -0.18 | +0.39 |
| jaccard | 1 | 0.412 | 0.494 | 0.159 | -0.69 | +0.09 | +0.70 |
| tfidf | 1 | 0.349 | 0.533 | 0.137 | -0.71 | +0.02 | +0.65 |
| bi_minilm | 3 | 0.684 | 0.789 | 0.173 | -0.14 | +0.04 | +0.40 |
| m3_minilm | 3 | 0.635 | 0.806 | 0.195 | +0.01 | +0.29 | +0.92 |
| cross_distilroberta | 3 | 0.633 | 0.740 | 0.202 | -0.23 | -0.15 | +0.71 |

## PAWS test (paraphrase vs word-scrambled non-paraphrase)

Mean predicted score (0-5) per label; *fooled* = share of non-paraphrases scored ≥ 4.

| Model | seeds | ROC-AUC | mean score, paraphrase | mean score, non-paraphrase | fooled |
|---|---|---|---|---|---|
| glove_avg | 1 | 0.480 | 3.634 | 3.636 | 0.0% |
| glove_sif | 1 | 0.484 | 4.049 | 4.049 | 79.1% |
| jaccard | 1 | 0.503 | 4.814 | 4.795 | 99.1% |
| tfidf | 1 | 0.528 | 4.791 | 4.760 | 97.1% |
| bi_minilm | 3 | 0.603 | 4.868 | 4.831 | 99.1% |
| m3_minilm | 3 | 0.651 | 4.742 | 4.714 | 99.6% |
| cross_distilroberta | 3 | 0.521 | 4.705 | 4.689 | 96.4% |

Multiple seeds: each metric is computed per seed, then averaged.
