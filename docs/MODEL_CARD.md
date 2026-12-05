# Model card — telco churn classifier

Status: **final for v1** (test set evaluated once on 2026-12-05). Validation numbers below come from the official `v1` run,
`make train VERSION=v1` in the trainer container (2026-12-01, Linux arm64, logged to MLflow).
An earlier macOS development run gave XGBoost val AP 0.649 instead of 0.668: XGBoost results differ
between platforms, so always quote the container run. Test-set numbers come from the single
`make evaluate-test VERSION=v1` run (`reports/test_metrics.json`).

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

## Validation results (v1 run, validation split, n = 1056)

| Exp | Model | AP (mean ± std over seeds) | ROC-AUC | Brier (in-sample) | Precision | Recall | F1 | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | prior | 0.2652 | 0.5000 | 0.1948 | n/a | n/a | n/a | 1.17 |
| E01 | LR | 0.6411 | 0.8385 | 0.1381 | 0.556 | 0.721 | 0.628 | 2.63 |
| E02 | XGBoost | 0.6683 | 0.8456 | 0.1349 | 0.548 | 0.768 | 0.640 | 2.70 |
| E03 | MLP | 0.6561 ± 0.0111 | 0.8389 | 0.1374 | 0.562 | 0.725 | 0.633 | 2.81 |
| E04 | MLP + pos_weight | 0.6504 ± 0.0094 | 0.8354 | 0.1382 | 0.545 | 0.736 | 0.626 | 2.81 |

Champion: **E02 XGBoost** (best validation AP). Threshold 0.3206 (`constrained_f1`),
`threshold_high` 0.6453, Platt a = 0.974, b = -0.904. Columns other than AP are for the seed-42 MLP.
Feature ablation: no measurable AP gain from the engineered features (LR ΔAP -0.002
[-0.005, +0.001], XGB ΔAP -0.002 [-0.010, +0.007]; `reports/feature_ablation.md`).

## Test results

Test split, n = 1057, evaluated once (2026-12-05). Point estimate [95% bootstrap CI]; thresholds
and calibration fitted on validation and frozen. Columns other than AP are seed 42 for the MLPs.

| Exp | Model | AP | ROC-AUC | Brier | Precision | Recall | F1 | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | prior | 0.265 [0.238, 0.293] | 0.500 | 0.195 | n/a | n/a | n/a | 1.14 |
| E01 | LR | 0.649 [0.587, 0.703] | 0.832 [0.805, 0.857] | 0.140 | 0.545 | 0.707 | 0.616 | 2.92 |
| **E02** | **XGBoost (v1)** | **0.659 [0.601, 0.714]** | **0.837 [0.811, 0.860]** | **0.139** | **0.528** | **0.736** | **0.615** | **2.96** |
| E03 | MLP | 0.650 [0.592, 0.703] | 0.834 [0.808, 0.859] | 0.140 | 0.539 | 0.696 | 0.607 | 2.74 |
| E04 | MLP + pos_weight | 0.652 [0.593, 0.705] | 0.831 [0.805, 0.856] | 0.140 | 0.549 | 0.721 | 0.623 | 2.81 |

Targets for the champion (met = point estimate meets the target):

| Target | Test value | 95% CI | Met |
| --- | --- | --- | --- |
| Brier <= 0.145 | 0.139 | [0.127, 0.150] | yes |
| Brier skill >= 0.25 | 0.288 | [0.232, 0.339] | yes |
| Lift@10% >= 2.5 | 2.96 | [2.61, 3.30] | yes |

Reading: test AP is 0.009 below validation AP, inside the noise of the CI. Recall at the frozen
threshold is 0.736 (validation 0.768), still above the 0.70 the threshold rule asked for. The four
experiments' test CIs overlap; the test set confirms the champion is useful, not that it beats LR
or the MLPs. The upper Brier CI (0.150) crosses the 0.145 target.

## Fairness

Validation, exploratory (`reports/fairness_val.md`, v1 run): gender TPR / FPR gaps are
inconclusive (CIs contain 0). SeniorCitizen FPR gap +0.19 [+0.09, +0.29] is **flagged**: senior
customers who do not churn are flagged more often at the global threshold. The pooled
validation + test table (`reports/fairness_test.md`, n = 2113) confirms it: SeniorCitizen FPR gap
**+0.16 [+0.09, +0.23], flagged**; selection-rate gap +0.22. Gender gaps stay inconclusive. The
table is report-only and does not change the model; review offers to senior customers by hand.

## Explanations

SHAP on the raw logit scaled by the Platt slope, so contributions sum to `logit(churn_score)`.
LR: `LinearExplainer`; XGBoost: `TreeExplainer`; MLP: `PermutationExplainer(seed=42)` (the
GradientExplainer default did not meet the residual bound on the pinned versions). Contributions
describe the model, not causes.

## Limitations

Snapshot data, not a 30-day forecast; one validation split and in-sample calibration Brier;
duplicate feature rows across splits; retention suggestions are unproven hypotheses. Input and score drift
are monitored against the training reference (PSI, alert above 0.2); accuracy after deployment is
not, because outcomes are not fed back. Retrained models pass a gate (AP, senior FPR gap, golden
rows) and are promoted by a person.
