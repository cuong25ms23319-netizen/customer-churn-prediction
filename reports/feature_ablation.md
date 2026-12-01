# Feature ablation (validation)

Engineered features (`total_services`, `support_services`, `charge_ratio`) vs raw only (45 vs 42 inputs). Delta AP with a paired bootstrap 95% CI (n_boot = 1000). This is an ablation, not a proof; "no measurable gain" is an accepted result.

| model | AP engineered | AP raw | delta AP | 95% CI | verdict |
| --- | --- | --- | --- | --- | --- |
| lr | 0.6412 | 0.6431 | -0.0019 | [-0.0052, +0.0011] | no measurable gain |
| xgb | 0.6494 | 0.6686 | -0.0192 | [-0.0409, +0.0029] | no measurable gain |
