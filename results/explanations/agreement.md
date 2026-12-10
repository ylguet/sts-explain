## Post-hoc methods vs M3's exact explanation

Each post-hoc method is applied to the alignment model, whose true word contributions are known. Spearman correlation per pair (mean [95% bootstrap CI]); *top word* = both name the same word as the one lowering similarity the most.

| Model | Method | Spearman with truth | Top word agrees | n pairs |
|---|---|---|---|---|
| m3_minilm | occlusion | 0.733 [0.702, 0.764] | 0.63 | 100 |
| m3_minilm | lime | 0.711 [0.666, 0.749] | 0.54 | 100 |
| m3_minilm | integrated_gradients | 0.575 [0.526, 0.624] | 0.50 | 100 |
| m3_minilm | attention | -0.019 [-0.071, 0.032] | n/a (unsigned) | 100 |

## Agreement between methods (mean Spearman over pairs)

**bi_minilm**

| | occlusion | lime | integrated_gradients | attention |
|---|---|---|---|---|
| occlusion | 1 | 0.76 | 0.43 | 0.07 |
| lime | 0.76 | 1 | 0.47 | 0.05 |
| integrated_gradients | 0.43 | 0.47 | 1 | -0.01 |
| attention | 0.07 | 0.05 | -0.01 | 1 |

**cross_distilroberta**

| | occlusion | lime | integrated_gradients | attention |
|---|---|---|---|---|
| occlusion | 1 | 0.74 | 0.62 | 0.22 |
| lime | 0.74 | 1 | 0.65 | 0.16 |
| integrated_gradients | 0.62 | 0.65 | 1 | 0.22 |
| attention | 0.22 | 0.16 | 0.22 | 1 |

**m3_minilm**

| | occlusion | lime | integrated_gradients | attention | alignment |
|---|---|---|---|---|---|
| occlusion | 1 | 0.78 | 0.52 | 0.09 | 0.73 |
| lime | 0.78 | 1 | 0.53 | 0.10 | 0.71 |
| integrated_gradients | 0.52 | 0.53 | 1 | 0.01 | 0.57 |
| attention | 0.09 | 0.10 | 0.01 | 1 | -0.02 |
| alignment | 0.73 | 0.71 | 0.57 | -0.02 | 1 |

## Cost and sanity checks

| Model | Method | ms / pair | Check |
|---|---|---|---|
| bi_minilm | occlusion | 41 |  |
| bi_minilm | lime | 371 | local fit R² mean 0.65 |
| bi_minilm | integrated_gradients | 92 | completeness error mean 0.000, max 0.002 (score points) |
| bi_minilm | attention | 26 |  |
| cross_distilroberta | occlusion | 88 |  |
| cross_distilroberta | lime | 802 | local fit R² mean 0.66 |
| cross_distilroberta | integrated_gradients | 202 | completeness error mean 0.019, max 0.144 (score points) |
| cross_distilroberta | attention | 40 |  |
| m3_minilm | occlusion | 36 |  |
| m3_minilm | lime | 343 | local fit R² mean 0.67 |
| m3_minilm | integrated_gradients | 87 | completeness error mean 0.000, max 0.002 (score points) |
| m3_minilm | attention | 26 |  |
| m3_minilm | alignment | 12 |  |
