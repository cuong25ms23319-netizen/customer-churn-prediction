# Feature ablation (validation)

Engineered features (`total_services`, `support_services`, `charge_ratio`) vs raw only (45 vs 42 inputs). Delta AP with a paired bootstrap 95% CI (n_boot = 1000). This is an ablation, not a proof; "no measurable gain" is an accepted result.

| model | AP engineered | AP raw | delta AP | 95% CI | verdict |
| --- | --- | --- | --- | --- | --- |
| lr | 0.6411 | 0.6433 | -0.0022 | [-0.0054, +0.0008] | no measurable gain |
| xgb | 0.6683 | 0.6703 | -0.0019 | [-0.0102, +0.0067] | no measurable gain |
