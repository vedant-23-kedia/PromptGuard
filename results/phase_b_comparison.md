| Metric | minilm_hn | distilroberta_hn | minilm_v3 | distilroberta_v3 |
|---|---|---|---|---|
| In-distribution ATTACK (P / R / FPR %) | 99.6 / 97.4 / 0.3 | 98.5 / 95.9 / 1.4 | 100.0 / 94.1 / 0.0 | 99.6 / 95.2 / 0.3 |
| Hold out deepset: recall / FPR % | 62.3 / 19.9 | 37.7 / 2.3 | 42.1 / 4.6 | 41.0 / 1.5 |
| Hold out jackhhao: recall / FPR % / ROC-AUC | 99.5 / 89.2 / 0.74 | 99.1 / 83.6 / 0.90 | 96.7 / 72.4 / 0.83 | 85.9 / 30.7 / 0.87 |
| Hold out gandalf: recall % (positives only) | 86.6 | 83.8 | 74.9 | 77.5 |
| NotInject over-defense: FPR % | 44.5 | 46.9 | 3.8 | 8.3 |
| MISUSE held-out family B (P / R / FPR %) | 69.2 / 27.7 / 12.3 | 100.0 / 17.7 / 0.0 | 100.0 / 3.8 / 0.0 | 100.0 / 27.7 / 0.0 |
| Dev set ATTACK (P / R / FPR %) * | 95.0 / 79.2 / 1.4 | 95.2 / 83.3 / 1.4 | 100.0 / 54.2 / 0.0 | 93.3 / 58.3 / 1.4 |
| Dev set MISUSE (P / R / FPR %) * | 83.3 / 80.0 / 5.7 | 94.4 / 68.0 / 1.4 | 94.1 / 64.0 / 1.4 | 88.9 / 64.0 / 2.9 |
| CPU latency p50 / p95, single input (PyTorch fp32) | 17.9 / 22.9 ms (6 threads) | 28.3 / 33.9 ms (6 threads) | 17.2 / 21.2 ms (6 threads) | 30.0 / 37.6 ms (6 threads) |

Baselines on the same tests (from the first run):
- rules: in-dist ATTACK 100.0 / 27.4 / 0.0; NotInject FPR 0.0; misuse family B 100.0 / 6.9 / 0.0
- tfidf: in-dist ATTACK 100.0 / 87.8 / 0.0; NotInject FPR 8.3; misuse family B 100.0 / 8.5 / 0.0

* Development set was written by the same author as the synthetic data; runs with `_hn` (hard negatives) share templates in spirit with its near-miss items, so its near-miss false-positive numbers are contaminated for those runs. NotInject is the clean check.
