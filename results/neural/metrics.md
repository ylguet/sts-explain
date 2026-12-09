| Model | stsb/validation (Pearson / Spearman) | stsb/test (Pearson / Spearman) | sick/test (Pearson / Spearman) | paws/test (AUC) |
|---|---|---|---|---|
| bi_distilroberta | 0.879 [0.866, 0.891] / 0.878 | 0.849 [0.835, 0.864] / 0.843 | 0.810 [0.798, 0.821] / 0.735 | 0.587 [0.576, 0.599] |
| bi_minilm | 0.898 [0.888, 0.907] / 0.895 | 0.860 [0.845, 0.875] / 0.855 | 0.838 [0.828, 0.847] / 0.780 | 0.600 [0.587, 0.612] |
| cross_distilroberta | 0.880 [0.867, 0.892] / 0.879 | 0.852 [0.836, 0.868] / 0.843 | 0.778 [0.766, 0.790] / 0.718 | 0.519 [0.506, 0.531] |

Brackets: 95% percentile bootstrap CI (1,000 resamples).
