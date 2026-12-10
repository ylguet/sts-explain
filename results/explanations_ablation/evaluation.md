## Plausibility (e-SNLI test, 200 contradiction + neutral pairs with human highlights)

Do the words a method says *lower* similarity match the words humans highlighted? Mean [95% bootstrap CI].

| Model | Method | AUPRC ↑ | R-precision ↑ | AUPRC contradiction | AUPRC neutral |
|---|---|---|---|---|---|
| m3_minilm | alignment | 0.610 [0.572, 0.648] | 0.510 [0.463, 0.551] | 0.597 | 0.623 |
| m3_minilm | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_uniform | alignment | 0.581 [0.543, 0.618] | 0.475 [0.429, 0.516] | 0.579 | 0.584 |
| m3_uniform | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_learned_w | alignment | 0.599 [0.561, 0.635] | 0.481 [0.433, 0.525] | 0.599 | 0.598 |
| m3_learned_w | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_hard_align | alignment | 0.610 [0.571, 0.648] | 0.513 [0.466, 0.557] | 0.597 | 0.624 |
| m3_hard_align | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_soft_align | alignment | 0.612 [0.574, 0.650] | 0.520 [0.476, 0.562] | 0.596 | 0.628 |
| m3_soft_align | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_no_calib | alignment | 0.589 [0.551, 0.625] | 0.501 [0.457, 0.543] | 0.578 | 0.601 |
| m3_no_calib | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
| m3_frozen | alignment | 0.597 [0.559, 0.632] | 0.498 [0.456, 0.539] | 0.570 | 0.625 |
| m3_frozen | random | 0.261 [0.246, 0.276] | 0.154 [0.139, 0.170] | 0.306 | 0.216 |
