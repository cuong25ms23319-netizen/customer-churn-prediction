# Model card — telco churn classifier (draft)

Status: **draft**. Validation numbers below come from the local development run
`make train-local VERSION=dev2 MODEL=auto` (2026-11-30, macOS arm64, `--no-mlflow`). The `v1`
bundle is produced by `make train VERSION=v1` in the trainer container and must be re-read from
`reports/metrics_val.json` afterwards. **Test-set numbers are TBD**: the test split is evaluated
once, after a human review of the validation numbers (`make evaluate-test`).

## Intended use

Rank current telco customers by churn risk so a retention team can prioritise outreach. Output is a
calibrated probability, a risk band and a rule-based suggestion. Not for pricing, credit or any
decision that affects a customer without a human in the loop.

## Data

IBM Telco Customer Churn sample (7,043 customers, 26.5% churn, 11 blank `TotalCharges` for
`tenure == 0`), commit-pinned URL and SHA-256 in `data/manifest.json`. Split `split_v1`: stratified,
seed 42, 4930 / 1056 / 1057 (train / validation / test). 71 rows repeat the 17 model input values
of an earlier row (`n_dup_features`); no de-duplication. `gender` and `SeniorCitizen` are never model inputs; they are
used only for the fairness audit.

## Model

- Inputs: 17 raw fields + 3 engineered (`total_services`, `support_services`, `charge_ratio`),
  one-hot / standardised to 45 float32 columns.
- Experiments: E00 prior baseline + 4 experiments (E01 logistic regression, E02 XGBoost with
  `scale_pos_weight`, E03 MLP, E04 MLP with `pos_weight`; MLPs over 3 seeds).
- Selection: best validation AP on raw logits; the simplest model within 0.01 AP wins
  (LR < XGB < MLP). Platt scaling on validation logits; threshold = max F1 with recall >= 0.70 and
  precision >= 0.50.

## Validation results (dev2 run, validation split, n = 1056)

| Exp | Model | AP (mean ± std over seeds) | ROC-AUC | Brier (in-sample) | Precision | Recall | F1 | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | prior | 0.2652 | 0.5000 | 0.1948 | n/a | n/a | n/a | 1.17 |
| E01 | LR | 0.6412 | 0.8386 | 0.1381 | 0.560 | 0.714 | 0.628 | 2.63 |
| E02 | XGBoost | 0.6494 | 0.8393 | 0.1381 | 0.580 | 0.721 | 0.643 | 2.78 |
| E03 | MLP | 0.6589 ± 0.0068 | 0.8390 | 0.1373 | 0.573 | 0.704 | 0.631 | 2.81 |
| E04 | MLP + pos_weight | 0.6504 ± 0.0094 | 0.8354 | 0.1382 | 0.545 | 0.736 | 0.626 | 2.81 |

Champion of that run: **E02 XGBoost** (E03 mean AP 0.6589 is best; E02 is the simplest candidate
within 0.01). Threshold 0.3496 (`constrained_f1`, feasible range [0.247, 0.369]),
`threshold_high` 0.6762, Platt a = 5.10, b = -1.05. Columns other than AP are for the seed-42 MLP.
Feature ablation: no measurable AP gain from the engineered features (LR ΔAP -0.002
[-0.005, +0.001], XGB ΔAP -0.019 [-0.041, +0.003]; `reports/feature_ablation.md`).

## Test results

TBD — filled once from `reports/test_metrics.json` after `make evaluate-test`. Targets (met = test
point estimate meets the target, CI always printed): Brier <= 0.145, Brier skill >= 0.25,
lift@10% >= 2.5. Missed targets are reported as missed.

## Fairness

Validation, exploratory (`reports/fairness_val.md`, dev2 run): gender TPR / FPR gaps are
inconclusive (CIs contain 0). SeniorCitizen FPR gap +0.20 [+0.10, +0.31] is **flagged**: senior
customers who do not churn are flagged more often at the global threshold. The pooled
validation + test table is produced once with the test run (`reports/fairness_test.md`); it is
report-only and does not change the model.

## Explanations

SHAP on the raw logit scaled by the Platt slope, so contributions sum to `logit(churn_score)`.
LR: `LinearExplainer`; XGBoost: `TreeExplainer`; MLP: `PermutationExplainer(seed=42)` (the
GradientExplainer default did not meet the residual bound on the pinned versions). Contributions
describe the model, not causes.

## Limitations

Snapshot data, not a 30-day forecast; one validation split and in-sample calibration Brier;
duplicate feature rows across splits; retention suggestions are unproven hypotheses; no monitoring
of data drift.
