# Fairness on pooled validation + test (report only)

Champion E02 (v1), threshold 0.3206, n = 2113. Gaps are first group minus second.

| attribute | metric | groups | gap | 95% CI | n | n_pos | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gender | tpr | Female - Male | -0.014 | [-0.090, +0.051] | 1036 / 1077 | 270 / 290 | inconclusive |
| gender | fpr | Female - Male | -0.010 | [-0.049, +0.035] | 1036 / 1077 | 270 / 290 | inconclusive |
| gender | selection_rate | Female - Male | -0.016 | [-0.055, +0.025] | 1036 / 1077 | 270 / 290 | report only |
| SeniorCitizen | tpr | 1 - 0 | +0.075 | [-0.004, +0.146] | 354 / 1759 | 150 / 410 | inconclusive |
| SeniorCitizen | fpr | 1 - 0 | +0.161 | [+0.093, +0.231] | 354 / 1759 | 150 / 410 | flag |
| SeniorCitizen | selection_rate | 1 - 0 | +0.224 | [+0.169, +0.283] | 354 / 1759 | 150 / 410 | report only |
