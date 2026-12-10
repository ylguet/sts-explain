| Configuration | Run | Dev Pearson [95% CI] | Dev Spearman | Best epoch / trained |
|---|---|---|---|---|
| bi_distilroberta | neural | 0.8792 [0.866, 0.891] | 0.8777 | 4 / 4 |
| bi_minilm | neural | 0.8979 [0.888, 0.907] | 0.8948 | 2 / 4 |
| bi_minilm_lr1e-5 | tune_bi_m3 | 0.8976 [0.887, 0.907] | 0.8944 | 3 / 4 |
| bi_minilm_lr5e-5 | tune_bi_m3 | 0.8952 [0.885, 0.905] | 0.8932 | 3 / 4 |
| cross_distilroberta_lr4e-5_6ep | tune_cross | 0.8858 [0.874, 0.897] | 0.8845 | 4 / 6 |
| cross_distilroberta_lr2e-5_6ep | tune_cross | 0.8841 [0.872, 0.896] | 0.8818 | 4 / 6 |
| cross_distilroberta | neural | 0.8796 [0.867, 0.892] | 0.8792 | 3 / 4 |
| m3_minilm_lr2e-5 | tune_bi_m3 | 0.8872 [0.876, 0.898] | 0.8932 | 4 / 4 |
| m3_minilm_lr5e-5 | tune_bi_m3 | 0.8870 [0.876, 0.897] | 0.8930 | 4 / 4 |
| m3_minilm_lr1e-5 | tune_bi_m3 | 0.8862 [0.875, 0.897] | 0.8916 | 4 / 4 |

Selection criterion: dev Spearman (official STS metric). The test set is not used. Rows without an `_lr` suffix are the day-2 runs (lr 2e-5, 4 epochs).
