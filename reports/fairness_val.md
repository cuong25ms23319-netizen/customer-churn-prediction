# Fairness on validation (exploratory)

Champion E02, threshold 0.3206, n = 1056. Gaps are first group minus second. Exploratory only: the pooled table is produced once with the test run.

| attribute | metric | groups | gap | 95% CI | n | n_pos | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gender | tpr | Female - Male | -0.041 | [-0.146, +0.058] | 496 / 560 | 134 / 146 | inconclusive |
| gender | fpr | Female - Male | -0.024 | [-0.083, +0.036] | 496 / 560 | 134 / 146 | inconclusive |
| gender | selection_rate | Female - Male | -0.023 | [-0.077, +0.034] | 496 / 560 | 134 / 146 | report only |
| SeniorCitizen | tpr | 1 - 0 | +0.047 | [-0.061, +0.153] | 161 / 895 | 71 / 209 | inconclusive |
| SeniorCitizen | fpr | 1 - 0 | +0.194 | [+0.093, +0.291] | 161 / 895 | 71 / 209 | flag |
| SeniorCitizen | selection_rate | 1 - 0 | +0.244 | [+0.159, +0.325] | 161 / 895 | 71 / 209 | report only |
