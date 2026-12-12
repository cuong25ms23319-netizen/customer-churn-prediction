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
- Experiments: E00 prior baseline + 4 experiments (E01 logistic regression with
  `class_weight="balanced"`, E02 XGBoost with `scale_pos_weight`, E03 MLP with standard BCE, E04
  MLP with weighted BCE (`pos_weight`); MLPs over 3 seeds). Two research experiments, E05
  autoencoder and E06 One-Class SVM, are reported under "Approaches not used".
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

## Business value (threshold by profit)

Source: `make profit`, `reports/profit_curve.md`, validation split. Assume a
call costs $10 plus one month's bill as a retention offer, 30% of called churners stay, and a
kept customer is worth 12 months of `MonthlyCharges`. Profit vs doing nothing: calling everyone
≈ $0, the current threshold 0.32 → $26,266, the best threshold 0.40 → $26,514. The curve is
flat between about 0.25 and 0.42, so the F1-based threshold is already close to the best. If
only 20% stay, the best threshold moves to 0.42 and earns $9,495 vs $6,487 at 0.32. The costs are
illustrative and the numbers are optimistic (threshold and calibration were fitted on the same
split).

The Executive dashboard applies the same assumptions (`src/churn/campaign.py`) to every customer
scored: customers to call, cost, expected revenue kept and expected profit. Profit-based
evaluation follows EMPC (Verbraken et al., IEEE TKDE 2013) in a simpler fixed-cost form.

## Approaches not used

- E05 autoencoder (reconstruction error) and E06 One-Class SVM (`reports/anomaly_baselines.md`),
  trained on non-churners only: validation AP 0.283 / 0.282, ROC-AUC 0.502 / 0.506, near random
  (AP of random = 0.265). Not scored on the locked test split; the serving model stays E02.
- SMOTE: not needed; threshold choice and calibration handle the 26% churn rate, and
  oversampling would distort the calibrated probabilities.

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

Report (`make shap`, `reports/shap_report.md`, validation split, v1): summary (beeswarm),
dependence for tenure and monthly charges, and a senior vs non-senior comparison.

- Top drivers by mean |SHAP|: Contract 0.80, tenure 0.43, InternetService 0.21, TechSupport 0.20,
  MonthlyCharges 0.20.
- Tenure pushes risk up until about month 18; monthly charges push it up from roughly $95.
- Customers who did not churn: seniors' scores are higher mainly through Contract (+0.28),
  InternetService (+0.14) and TechSupport (+0.13). The model does not use age; the FPR gap comes
  from seniors more often having month-to-month contracts, fiber and no tech support.

`/ui` shows the same SHAP values per customer as a waterfall for the care team.

Actions from SHAP: for medium and high risk, `/predict` takes the strongest reason that raises
the risk and that the company can act on (Contract, tenure, TechSupport, OnlineSecurity,
MonthlyCharges, InternetService, PaymentMethod) and maps it to an action; it returns that feature
as `main_reason`. Low risk, MLP bundles (explainer too slow per request) and customers with no
actionable reason use the fixed rules. Cost: load-test p95 83.2–92.7 ms over runs vs 84.2 ms before (target
< 100 ms). When a second actionable reason also raises the risk, `/predict` returns it as
`second_action` / `second_reason` (for example: longer contract, then tech support). The actions
remain hypotheses: their effect on retention is not measured; an A/B test and an uplift model
would be the next step.

## Limitations

Snapshot data, not a 30-day forecast; one validation split and in-sample calibration Brier;
duplicate feature rows across splits; retention suggestions are unproven hypotheses. Input and score drift
are monitored against the training reference (PSI, alert above 0.2); accuracy after deployment is
not, because outcomes are not fed back. Retrained models pass a gate (AP, senior FPR gap, golden
rows) and are promoted by a person.
