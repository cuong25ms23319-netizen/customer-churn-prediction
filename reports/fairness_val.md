# Fairness on validation (exploratory)

Champion E07, threshold 0.3658, n = 1056. Gaps are first group minus second. Exploratory only: the pooled table is produced once with the test run.

| attribute | metric | groups | gap | 95% CI | n | n_pos | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gender | tpr | Female - Male | +0.017 | [-0.090, +0.120] | 496 / 560 | 134 / 146 | inconclusive |
| gender | fpr | Female - Male | +0.013 | [-0.041, +0.064] | 496 / 560 | 134 / 146 | inconclusive |
| gender | selection_rate | Female - Male | +0.019 | [-0.034, +0.073] | 496 / 560 | 134 / 146 | report only |
| SeniorCitizen | tpr | 1 - 0 | +0.025 | [-0.095, +0.149] | 161 / 895 | 71 / 209 | inconclusive |
| SeniorCitizen | fpr | 1 - 0 | +0.182 | [+0.087, +0.283] | 161 / 895 | 71 / 209 | flag |
| SeniorCitizen | selection_rate | 1 - 0 | +0.225 | [+0.139, +0.306] | 161 / 895 | 71 / 209 | report only |
