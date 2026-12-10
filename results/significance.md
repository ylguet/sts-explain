Paired bootstrap (1000 resamples) on STS-B test, Pearson; multi-seed models: seed 42.

| A | B | r(A) | r(B) | Δ = A − B | 95% CI of Δ | p | significant |
|---|---|---|---|---|---|---|---|
| glove_avg | glove_sif | 0.466 | 0.665 | -0.198 | [-0.230, -0.168] | < 0.001 | yes |
| glove_avg | jaccard | 0.466 | 0.568 | -0.101 | [-0.140, -0.066] | < 0.001 | yes |
| glove_avg | tfidf | 0.466 | 0.580 | -0.113 | [-0.155, -0.073] | < 0.001 | yes |
| glove_avg | bi_distilroberta | 0.466 | 0.849 | -0.383 | [-0.428, -0.346] | < 0.001 | yes |
| glove_avg | bi_minilm | 0.466 | 0.860 | -0.393 | [-0.439, -0.352] | < 0.001 | yes |
| glove_avg | cross_distilroberta | 0.466 | 0.856 | -0.389 | [-0.433, -0.351] | < 0.001 | yes |
| glove_avg | m3_minilm | 0.466 | 0.858 | -0.392 | [-0.439, -0.351] | < 0.001 | yes |
| glove_sif | jaccard | 0.665 | 0.568 | +0.097 | [+0.061, +0.130] | < 0.001 | yes |
| glove_sif | tfidf | 0.665 | 0.580 | +0.085 | [+0.051, +0.120] | < 0.001 | yes |
| glove_sif | bi_distilroberta | 0.665 | 0.849 | -0.185 | [-0.212, -0.158] | < 0.001 | yes |
| glove_sif | bi_minilm | 0.665 | 0.860 | -0.195 | [-0.224, -0.167] | < 0.001 | yes |
| glove_sif | cross_distilroberta | 0.665 | 0.856 | -0.191 | [-0.219, -0.165] | < 0.001 | yes |
| glove_sif | m3_minilm | 0.665 | 0.858 | -0.193 | [-0.222, -0.164] | < 0.001 | yes |
| jaccard | tfidf | 0.568 | 0.580 | -0.012 | [-0.038, +0.016] | 0.424 | no |
| jaccard | bi_distilroberta | 0.568 | 0.849 | -0.282 | [-0.318, -0.251] | < 0.001 | yes |
| jaccard | bi_minilm | 0.568 | 0.860 | -0.292 | [-0.326, -0.260] | < 0.001 | yes |
| jaccard | cross_distilroberta | 0.568 | 0.856 | -0.288 | [-0.319, -0.258] | < 0.001 | yes |
| jaccard | m3_minilm | 0.568 | 0.858 | -0.290 | [-0.325, -0.259] | < 0.001 | yes |
| tfidf | bi_distilroberta | 0.580 | 0.849 | -0.270 | [-0.307, -0.234] | < 0.001 | yes |
| tfidf | bi_minilm | 0.580 | 0.860 | -0.280 | [-0.315, -0.244] | < 0.001 | yes |
| tfidf | cross_distilroberta | 0.580 | 0.856 | -0.276 | [-0.312, -0.239] | < 0.001 | yes |
| tfidf | m3_minilm | 0.580 | 0.858 | -0.278 | [-0.315, -0.243] | < 0.001 | yes |
| bi_distilroberta | bi_minilm | 0.849 | 0.860 | -0.010 | [-0.022, +0.002] | 0.092 | no |
| bi_distilroberta | cross_distilroberta | 0.849 | 0.856 | -0.006 | [-0.019, +0.006] | 0.282 | no |
| bi_distilroberta | m3_minilm | 0.849 | 0.858 | -0.009 | [-0.021, +0.003] | 0.132 | no |
| bi_minilm | cross_distilroberta | 0.860 | 0.856 | +0.004 | [-0.009, +0.017] | 0.608 | no |
| bi_minilm | m3_minilm | 0.860 | 0.858 | +0.001 | [-0.005, +0.007] | 0.700 | no |
| cross_distilroberta | m3_minilm | 0.856 | 0.858 | -0.003 | [-0.015, +0.011] | 0.748 | no |
