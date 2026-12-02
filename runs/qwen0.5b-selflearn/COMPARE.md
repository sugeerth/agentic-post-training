# Before / after: qwen0.5b-selflearn

Suite `calc-v1` (120 problems, fingerprint `d10c630233b2`), greedy decoding, same questions before and after.

**Verdict: improved.** Accuracy 37.5% -> 60.0% (+22.5 pts, 95% CI +15.0 pts to +30.8 pts). Fixed 29, broke 2; exact McNemar p < 0.0001.

| | n | before | after | fixed | broken |
|---|---|---|---|---|---|
| **all** | 120 | **37.5%** | **60.0%** | 29 | 2 |
| level 1 | 20 | 90% | 100% | 2 | 0 |
| level 2 | 20 | 75% | 95% | 4 | 0 |
| level 3 | 20 | 20% | 70% | 10 | 0 |
| level 4 | 20 | 25% | 45% | 6 | 2 |
| level 5 | 20 | 10% | 35% | 5 | 0 |
| level 6 | 20 | 5% | 15% | 2 | 0 |

Tool calls per problem: 0.97 -> 2.50.
