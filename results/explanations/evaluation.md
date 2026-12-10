## Faithfulness (ERASER AOPC over 10/20/30/50% of words, STS-B test, 100 pairs)

Comprehensiveness: score drop when the top words are deleted (higher = more faithful). Sufficiency: score drop when *only* the top words are kept (lower = more faithful). Units: STS points (0-5). Mean [95% bootstrap CI].

| Model | Method | Comprehensiveness ↑ | Sufficiency ↓ |
|---|---|---|---|
| bi_minilm | occlusion | 1.561 [1.417, 1.697] | -0.587 [-0.751, -0.412] |
| bi_minilm | lime | 1.692 [1.532, 1.839] | -0.804 [-1.064, -0.554] |
| bi_minilm | integrated_gradients | 1.916 [1.711, 2.115] | 1.180 [0.802, 1.552] |
| bi_minilm | attention | 0.549 [0.410, 0.688] | 0.520 [0.294, 0.744] |
| bi_minilm | random | 0.848 [0.721, 0.971] | 1.588 [1.360, 1.811] |
| cross_distilroberta | occlusion | 1.497 [1.301, 1.676] | -0.375 [-0.628, -0.126] |
| cross_distilroberta | lime | 1.674 [1.469, 1.869] | -0.540 [-0.795, -0.273] |
| cross_distilroberta | integrated_gradients | 1.558 [1.363, 1.747] | -0.123 [-0.352, 0.104] |
| cross_distilroberta | attention | 0.363 [0.198, 0.537] | 1.201 [0.953, 1.448] |
| cross_distilroberta | random | 0.895 [0.755, 1.037] | 1.789 [1.518, 2.047] |
| m3_minilm | alignment | 1.845 [1.659, 2.035] | -0.625 [-0.953, -0.313] |
| m3_minilm | occlusion | 1.841 [1.668, 2.006] | -0.528 [-0.742, -0.321] |
| m3_minilm | lime | 1.884 [1.710, 2.048] | -0.873 [-1.154, -0.619] |
| m3_minilm | integrated_gradients | 2.186 [1.971, 2.403] | 1.240 [0.878, 1.593] |
| m3_minilm | attention | 0.616 [0.460, 0.774] | 0.916 [0.665, 1.156] |
| m3_minilm | random | 0.949 [0.817, 1.073] | 2.200 [1.962, 2.439] |

## Plausibility (e-SNLI test, 200 contradiction + neutral pairs with human highlights)

Do the words a method says *lower* similarity match the words humans highlighted? Mean [95% bootstrap CI].

| Model | Method | AUPRC ↑ | R-precision ↑ | AUPRC contradiction | AUPRC neutral |
|---|---|---|---|---|---|
| bi_minilm | occlusion | 0.525 [0.486, 0.563] | 0.442 [0.400, 0.487] | 0.503 | 0.547 |
| bi_minilm | lime | 0.469 [0.430, 0.507] | 0.381 [0.338, 0.422] | 0.510 | 0.429 |
| bi_minilm | integrated_gradients | 0.612 [0.577, 0.650] | 0.512 [0.470, 0.553] | 0.598 | 0.627 |
| bi_minilm | attention | 0.295 [0.271, 0.319] | 0.173 [0.141, 0.203] | 0.296 | 0.294 |
| bi_minilm | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| cross_distilroberta | occlusion | 0.457 [0.415, 0.497] | 0.364 [0.318, 0.409] | 0.467 | 0.447 |
| cross_distilroberta | lime | 0.439 [0.401, 0.477] | 0.343 [0.299, 0.385] | 0.468 | 0.410 |
| cross_distilroberta | integrated_gradients | 0.347 [0.309, 0.384] | 0.249 [0.212, 0.288] | 0.392 | 0.301 |
| cross_distilroberta | attention | 0.339 [0.313, 0.365] | 0.196 [0.163, 0.232] | 0.353 | 0.324 |
| cross_distilroberta | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_minilm | alignment | 0.610 [0.572, 0.648] | 0.510 [0.463, 0.551] | 0.597 | 0.623 |
| m3_minilm | occlusion | 0.563 [0.525, 0.604] | 0.480 [0.438, 0.522] | 0.555 | 0.571 |
| m3_minilm | lime | 0.513 [0.474, 0.550] | 0.422 [0.380, 0.464] | 0.527 | 0.499 |
| m3_minilm | integrated_gradients | 0.613 [0.576, 0.652] | 0.510 [0.469, 0.553] | 0.600 | 0.627 |
| m3_minilm | attention | 0.301 [0.277, 0.325] | 0.179 [0.146, 0.209] | 0.301 | 0.300 |
| m3_minilm | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
