Paired bootstrap tests (1000 resamples), seed-42 models. *p (Holm)* is corrected for the 18 comparisons in this table; significant = Holm p < 0.05.

| Test set | A | B | A | B | Δ = A − B | 95% CI of Δ | p | p (Holm) | significant |
|---|---|---|---|---|---|---|---|---|---|
| STS-B test (r) | glove_sif | bi_minilm | 0.665 | 0.860 | -0.195 | [-0.224, -0.167] | < 0.001 | ≤ 0.018 | yes |
| SICK test (r) | glove_sif | bi_minilm | 0.684 | 0.838 | -0.154 | [-0.166, -0.142] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | glove_sif | bi_minilm | 0.484 | 0.600 | -0.115 | [-0.127, -0.104] | < 0.001 | ≤ 0.018 | yes |
| STS-B test (r) | glove_sif | cross_distilroberta | 0.665 | 0.856 | -0.191 | [-0.219, -0.165] | < 0.001 | ≤ 0.018 | yes |
| SICK test (r) | glove_sif | cross_distilroberta | 0.684 | 0.792 | -0.108 | [-0.119, -0.096] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | glove_sif | cross_distilroberta | 0.484 | 0.522 | -0.038 | [-0.053, -0.024] | < 0.001 | ≤ 0.018 | yes |
| STS-B test (r) | glove_sif | m3_minilm | 0.665 | 0.858 | -0.193 | [-0.222, -0.164] | < 0.001 | ≤ 0.018 | yes |
| SICK test (r) | glove_sif | m3_minilm | 0.684 | 0.827 | -0.142 | [-0.154, -0.132] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | glove_sif | m3_minilm | 0.484 | 0.651 | -0.167 | [-0.178, -0.156] | < 0.001 | ≤ 0.018 | yes |
| STS-B test (r) | bi_minilm | cross_distilroberta | 0.860 | 0.856 | +0.004 | [-0.009, +0.017] | 0.608 | 1.000 | no |
| SICK test (r) | bi_minilm | cross_distilroberta | 0.838 | 0.792 | +0.046 | [+0.040, +0.052] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | bi_minilm | cross_distilroberta | 0.600 | 0.522 | +0.077 | [+0.064, +0.090] | < 0.001 | ≤ 0.018 | yes |
| STS-B test (r) | bi_minilm | m3_minilm | 0.860 | 0.858 | +0.001 | [-0.005, +0.007] | 0.700 | 1.000 | no |
| SICK test (r) | bi_minilm | m3_minilm | 0.838 | 0.827 | +0.011 | [+0.007, +0.014] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | bi_minilm | m3_minilm | 0.600 | 0.651 | -0.051 | [-0.056, -0.047] | < 0.001 | ≤ 0.018 | yes |
| STS-B test (r) | cross_distilroberta | m3_minilm | 0.856 | 0.858 | -0.003 | [-0.015, +0.011] | 0.748 | 1.000 | no |
| SICK test (r) | cross_distilroberta | m3_minilm | 0.792 | 0.827 | -0.035 | [-0.041, -0.029] | < 0.001 | ≤ 0.018 | yes |
| PAWS test (AUC) | cross_distilroberta | m3_minilm | 0.522 | 0.651 | -0.129 | [-0.142, -0.115] | < 0.001 | ≤ 0.018 | yes |
