# Five-fold cross-validation, all 2000 questions

| Policy | Accuracy (%) | Share of strongest's compute | Gain vs fixed mix (points) [95% CI] | McNemar p vs strongest |
|---|---|---|---|---|
| kNN, oracle label | 45.9 | 90% | -0.5 [-1.3, +0.2] | 0.00379 |
| kNN, correctness | 45.8 | 86% | -0.3 [-1.3, +0.6] | 0.0124 |
| logistic regression, oracle label | 46.1 | 93% | -0.5 [-1.1, +0.2] | 0.00432 |
| logistic regression, correctness | 44.2 | 78% | -1.3 [-2.6, -0.2] | 2.49e-06 |
| neural router, correctness | 43.8 ± 0.5 | 77% | -1.7 [-3.6, -0.8] | 7.65e-10 |
| neural router, oracle label | 45.7 ± 0.3 | 87% | -0.5 [-1.7, +0.3] | 0.00061 |
| always A_direct_small | 15.4 | 1% | +0.0 [+0.0, +0.0] | 2.02e-114 |
| always B_direct_large | 21.9 | 7% | -4.3 [-6.2, -2.4] | 1.07e-74 |
| always C_rag_small | 39.1 | 13% | +0.0 [-0.0, +0.0] | 2.77e-18 |
| always D_rag_large | 44.8 | 66% | +0.0 [-0.4, +0.0] | 0.00313 |
| always E_iterative_large | 47.0 | 100% | +0.0 [+0.0, +0.0] | 1 |
| oracle (upper bound) | 62.5 | 61% | +18.2 [+16.5, +19.8] | 1.92e-93 |
