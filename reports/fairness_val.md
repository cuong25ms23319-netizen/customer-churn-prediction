# Fairness on validation (exploratory)

Champion E02, threshold 0.3496, n = 1056. Gaps are first group minus second. Exploratory only: the pooled table is produced once with the test run.

| attribute | metric | groups | gap | 95% CI | n | n_pos | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gender | tpr | Female - Male | +0.019 | [-0.087, +0.121] | 496 / 560 | 134 / 146 | inconclusive |
| gender | fpr | Female - Male | -0.001 | [-0.058, +0.054] | 496 / 560 | 134 / 146 | inconclusive |
| gender | selection_rate | Female - Male | +0.010 | [-0.049, +0.065] | 496 / 560 | 134 / 146 | report only |
| SeniorCitizen | tpr | 1 - 0 | +0.071 | [-0.040, +0.182] | 161 / 895 | 71 / 209 | inconclusive |
| SeniorCitizen | fpr | 1 - 0 | +0.202 | [+0.104, +0.309] | 161 / 895 | 71 / 209 | flag |
| SeniorCitizen | selection_rate | 1 - 0 | +0.256 | [+0.173, +0.337] | 161 / 895 | 71 / 209 | report only |
