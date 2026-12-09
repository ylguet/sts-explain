| A | B | r(A) | r(B) | Δ = A − B | 95% CI of Δ | p | significant |
|---|---|---|---|---|---|---|---|
| tfidf | glove_sif | 0.580 | 0.665 | -0.085 | [-0.120, -0.051] | < 0.001 | yes |
| tfidf | bi_distilroberta | 0.580 | 0.849 | -0.270 | [-0.307, -0.234] | < 0.001 | yes |
| tfidf | bi_minilm | 0.580 | 0.860 | -0.280 | [-0.315, -0.244] | < 0.001 | yes |
| tfidf | cross_distilroberta | 0.580 | 0.852 | -0.272 | [-0.309, -0.236] | < 0.001 | yes |
| glove_sif | bi_distilroberta | 0.665 | 0.849 | -0.185 | [-0.212, -0.158] | < 0.001 | yes |
| glove_sif | bi_minilm | 0.665 | 0.860 | -0.195 | [-0.224, -0.167] | < 0.001 | yes |
| glove_sif | cross_distilroberta | 0.665 | 0.852 | -0.188 | [-0.215, -0.160] | < 0.001 | yes |
| bi_distilroberta | bi_minilm | 0.849 | 0.860 | -0.010 | [-0.022, +0.002] | 0.092 | no |
| bi_distilroberta | cross_distilroberta | 0.849 | 0.852 | -0.003 | [-0.015, +0.010] | 0.574 | no |
| bi_minilm | cross_distilroberta | 0.860 | 0.852 | +0.007 | [-0.006, +0.020] | 0.286 | no |
