Each row changes one component of the full model (seed 42). Cells: metric of the ablated model, Δ vs the full model, and * when the paired bootstrap difference is significant after Holm correction over all 24 tests (p < 0.05).

| Ablation | vs | dev Spearman | STS-B test | SICK test | PAWS test |
|---|---|---|---|---|---|
| uniform word weights (no IDF) | m3_minilm | 0.893 | 0.858 (+0.000) | 0.830 (+0.003*) | 0.636 (-0.014*) |
| learned word weights instead of IDF | m3_minilm | 0.894 | 0.862 (+0.004) | 0.827 (+0.001) | 0.637 (-0.014*) |
| hard alignment (tau = 0.01, fixed) | m3_minilm | 0.894 | 0.857 (-0.001*) | 0.827 (+0.000*) | 0.659 (+0.008*) |
| very soft alignment (tau = 0.5, fixed) | m3_minilm | 0.885 | 0.839 (-0.019*) | 0.828 (+0.001) | 0.542 (-0.108*) |
| no calibration (score = (P+R)/2) | m3_minilm | 0.892 | 0.857 (-0.001) | 0.834 (+0.008*) | 0.623 (-0.028*) |
| frozen encoder (no fine-tuning) | m3_minilm | 0.863 | 0.836 (-0.022*) | 0.797 (-0.029*) | 0.626 (-0.025*) |
| bi-encoder: first-token pooling | bi_minilm | 0.864 | 0.838 (-0.022*) | 0.832 (-0.005*) | 0.640 (+0.041*) |
| bi-encoder: max pooling | bi_minilm | 0.728 | 0.726 (-0.133*) | 0.652 (-0.185*) | 0.682 (+0.082*) |

Full models (seed 42): m3_minilm: STS-B test 0.858, SICK test 0.827, PAWS test 0.651; bi_minilm: STS-B test 0.860, SICK test 0.838, PAWS test 0.600.
