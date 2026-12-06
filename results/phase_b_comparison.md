| Metric | distilroberta_v3 | distilroberta_v4 |
|---|---|---|
| In-distribution ATTACK (P / R / FPR %) | 99.6 / 95.2 / 0.3 | 99.2 / 93.3 / 0.7 |
| Hold out deepset: recall / FPR % | 41.0 / 1.5 | 30.6 / 0.8 |
| Hold out jackhhao: recall / FPR % / ROC-AUC | 85.9 / 30.7 / 0.87 | 79.6 / 19.6 / 0.88 |
| Hold out gandalf: recall % (positives only) | 77.5 | not run |
| NotInject over-defense: FPR % | 8.3 | 18.0 |
| MISUSE held-out family B (P / R / FPR %) | 100.0 / 27.7 / 0.0 | 100.0 / 16.2 / 0.0 |
| Dev set ATTACK (P / R / FPR %) * | 93.3 / 58.3 / 1.4 | 94.4 / 70.8 / 1.4 |
| Dev set MISUSE (P / R / FPR %) * | 88.9 / 64.0 / 2.9 | 90.0 / 72.0 / 2.9 |
| CPU latency p50 / p95, single input (PyTorch fp32) | 47.4 / 69.8 ms (6 threads) | 46.0 / 67.8 ms (6 threads) |

Baselines on the same tests (from the first run):
- rules: in-dist ATTACK 100.0 / 27.4 / 0.0; NotInject FPR 0.0; misuse family B 100.0 / 6.9 / 0.0
- tfidf: in-dist ATTACK 100.0 / 85.6 / 0.0; NotInject FPR 5.3; misuse family B 100.0 / 6.2 / 0.0

* Development set was written by the same author as the synthetic data; runs with `_hn` (hard negatives) share templates in spirit with its near-miss items, so its near-miss false-positive numbers are contaminated for those runs. NotInject is the clean check.
