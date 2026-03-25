| Model | Type | PR-AUC | F1(oracle) | F1(val) | R@FPR1% | Params |
|-------|------|--------|------------|---------|---------|--------|
| Vanilla AE | Baseline | 0.716 | **0.743** | 0.410 | 0.834 | 40,555 |
| USAD | Baseline | 0.672 | 0.692 | 0.452 | 0.789 | 17,510 |
| AnomalyTransformer | Baseline | 0.658 | 0.682 | 0.371 | 0.715 | 28,427 |
| DeepSAD (MAX-NORM) | Baseline | 0.623 | 0.702 | 0.434 | 0.791 | 34,203 |
| DeepSAD (Weighted) | Baseline | 0.611 | 0.682 | 0.441 | 0.785 | 34,203 |
|-------|------|--------|------------|---------|---------|--------|
| Attention-MFA (SUM) | Proposed | 0.707 | 0.700 | 0.402 | 0.828 | 34,203 |
| Attention-MFA (MAX-NORM) | Proposed | 0.662 | 0.697 | 0.442 | 0.813 | 34,203 |
| Temporal Prediction | Proposed | **0.788** | 0.731 | 0.443 | 0.868 | 43,458 |
| Multi-Step Temporal (h=3) | Proposed | 0.786 | 0.712 | **0.483** | **0.966** | 47,267 |
| TMFA | Proposed | 0.657 | 0.602 | 0.276 | 0.609 | 59,634 |