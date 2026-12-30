# Model card — telco churn classifier

Status: **production model is `v5` (E07), since 2026-12-19.** Validation numbers come from the
official `v5` run, `make train VERSION=v5` in the trainer container (Linux arm64, logged to
MLflow); E00–E04 reproduce the `v1` run of 2026-12-01. The single-seed XGBoost run is fragile under early stopping
(on macOS seed 42 stops at 6 trees and gives val AP 0.649; other seeds give 0.666-0.672, the
container run 0.668), so always quote the container run. For E07, AP, precision, recall and F1 on
validation are also slightly optimistic: its five nets early-stop on validation AP, and the
threshold and calibration are fitted there (an audit put the effect on AP at 0.005 or less).
Test-set numbers come from the single `make evaluate-test VERSION=v1` run of 2026-12-05
(`reports/test_metrics.json`); they cover E00–E04. E07 has not been scored on the test split.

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
- E07, the production model: five MLPs with periodic numeric embeddings (MLP-PLR; Gorishniy et
  al., NeurIPS 2022), 6 numeric columns embedded to 16 dimensions each, two hidden layers of
  256, dropout 0.1. Each is trained with binary cross-entropy against soft labels: the
  out-of-fold probabilities of TabICL (pretrained tabular transformer, package `tabicl` 2.2.1,
  BSD-3-Clause) on the train split (`scripts/distill_teacher.py`,
  `splits/teacher_tabicl_split_v1.json`). Early stopping on validation AP with the true labels.
  The bundle serves the mean of the five logits. TabICL is used only at training time.
- Selection: E07 is named as the production experiment in `configs/train.yaml`
  (`selection.production`), decided by the 10-fold CV study below. If its teacher scores are
  missing or cover under 90% of the training rows, the fallback rule is best validation AP on
  raw logits, simplest model within 0.01 AP (LR < XGB < MLP). A retrain trains E07 only, after
  TabICL scores the new training customers, so its coverage stays at 100%. Platt scaling on validation logits; threshold = max F1 with recall >= 0.70 and
  precision >= 0.50.

## Validation results (v5 run, validation split, n = 1056)

| Exp | Model | AP (mean ± std over seeds) | ROC-AUC | Brier (in-sample) | Precision | Recall | F1 | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | prior | 0.2652 | 0.5000 | 0.1948 | n/a | n/a | n/a | 1.17 |
| E01 | LR | 0.6411 | 0.8385 | 0.1381 | 0.556 | 0.721 | 0.628 | 2.63 |
| E02 | XGBoost | 0.6683 | 0.8456 | 0.1349 | 0.548 | 0.768 | 0.640 | 2.70 |
| E03 | MLP | 0.6561 ± 0.0111 | 0.8389 | 0.1374 | 0.562 | 0.725 | 0.633 | 2.81 |
| E04 | MLP + pos_weight | 0.6504 ± 0.0094 | 0.8354 | 0.1382 | 0.545 | 0.736 | 0.626 | 2.81 |
| **E07** | **MLP-PLR × 5, distilled** | **0.6693** | **0.8479** | **0.1341** | **0.594** | **0.700** | **0.643** | **2.74** |

Champion: **E07** (`v5`). Threshold 0.3658 (`constrained_f1`), `threshold_high` 0.6448, Platt
a = 0.888, b = 0.064. XGBoost `v1` (E02): threshold 0.3206, `threshold_high` 0.6453, Platt
a = 0.974, b = -0.904. For E03 and E04, columns other than AP are for the seed-42 MLP. On this
one split E07 and XGBoost differ by 0.001 AP, far inside the noise; the CV study is the evidence.

## Cross-validation: E07 against XGBoost

`make distill`, `reports/distillation.md`: 2 × 5-fold CV on train + validation (5,986 customers).
The 95% intervals use the Nadeau-Bengio correction, because folds share training rows.

| Model | AP | ROC-AUC | E07 minus this model (AP) |
| --- | --- | --- | --- |
| TabICL, used directly (teacher) | 0.673 | 0.853 | -0.001 [-0.004, +0.003] |
| **E07** | **0.672** | **0.852** | |
| XGBoost regressor taught by TabICL | 0.672 | 0.852 | +0.000 [-0.003, +0.003] |
| XGBoost, tuned (18 configs) | 0.668 | 0.850 | +0.005 [-0.007, +0.017] |
| MLP-PLR × 5 on 0/1 labels | 0.667 | 0.849 | +0.006 [-0.003, +0.014] |
| XGBoost, production config, 5 seeds | 0.665 | 0.849 | +0.008 [-0.002, +0.017] |
| XGBoost, production config, 1 seed | 0.657 | 0.847 | +0.015 [-0.003, +0.034] |

Every interval contains 0. E07 is on par with XGBoost and slightly higher on average; it is not
shown to be better. The student reaches its teacher. A tree student reaches it too, so the gain
comes from the soft labels. E07 is the production model because the course requires deep
learning and it matches or exceeds each baseline. Model choice, the XGBoost grid and the 5-seed
setting were all made on these 10 folds, which favours whichever model was looked at most.
Feature ablation: no measurable AP gain from the engineered features (LR ΔAP -0.002
[-0.005, +0.001], XGB ΔAP -0.002 [-0.010, +0.007]; `reports/feature_ablation.md`).

## Test results (E00–E04; E07 not scored)

Test split, n = 1057, evaluated once (2026-12-05). Point estimate [95% bootstrap CI]; thresholds
and calibration fitted on validation and frozen. Columns other than AP are seed 42 for the MLPs.

| Exp | Model | AP | ROC-AUC | Brier | Precision | Recall | F1 | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | prior | 0.265 [0.238, 0.293] | 0.500 | 0.195 | n/a | n/a | n/a | 1.14 |
| E01 | LR | 0.649 [0.587, 0.703] | 0.832 [0.805, 0.857] | 0.140 | 0.545 | 0.707 | 0.616 | 2.92 |
| **E02** | **XGBoost (v1)** | **0.659 [0.601, 0.714]** | **0.837 [0.811, 0.860]** | **0.139** | **0.528** | **0.736** | **0.615** | **2.96** |
| E03 | MLP | 0.650 [0.592, 0.703] | 0.834 [0.808, 0.859] | 0.140 | 0.539 | 0.696 | 0.607 | 2.74 |
| E04 | MLP + pos_weight | 0.652 [0.593, 0.705] | 0.831 [0.805, 0.856] | 0.140 | 0.549 | 0.721 | 0.623 | 2.81 |

Targets, checked for XGBoost `v1`, the champion at the time (met = point estimate meets the target):

| Target | Test value | 95% CI | Met |
| --- | --- | --- | --- |
| Brier <= 0.145 | 0.139 | [0.127, 0.150] | yes |
| Brier skill >= 0.25 | 0.288 | [0.232, 0.339] | yes |
| Lift@10% >= 2.5 | 2.96 | [2.61, 3.30] | yes |

Reading: test AP is 0.009 below validation AP, inside the noise of the CI. Recall at the frozen
threshold is 0.736 (validation 0.768), still above the 0.70 the threshold rule asked for. The four
experiments' test CIs overlap; the test set confirms the champion is useful, not that it beats LR
or the MLPs. The upper Brier CI (0.150) crosses the 0.145 target.

E07 was built after this run. The test split is used once, so E07 has no test numbers; its
evidence is the validation run and the CV study above. Scoring it on the test split is a
decision for the team, and the result could not separate it from XGBoost (the AP interval is
about ±0.06).

## Business value (threshold by profit)

Source: `make profit`, `reports/profit_curve.md`, validation split. Assume a
call costs $10 plus one month's bill as a retention offer, 30% of called churners stay, and a
kept customer is worth 12 months of `MonthlyCharges`. Profit vs doing nothing: calling everyone
≈ $0, the current threshold 0.37 → $26,649, the best threshold 0.27 → $26,774 (`v5`). The curve
is flat over that range, so the F1-based threshold is already close to the best. If only 20%
stay, the best threshold moves to 0.45 and earns $9,883 vs $8,429 at 0.37. The costs are
illustrative and the numbers are optimistic (threshold and calibration were fitted on the same
split).

The Grafana dashboard (row "Business impact") applies the same assumptions (`src/churn/campaign.py`) to every customer
scored: customers to call, cost, expected revenue kept and expected profit. Profit-based
evaluation follows EMPC (Verbraken et al., IEEE TKDE 2013) in a simpler fixed-cost form.

## Approaches not used

- E05 autoencoder (reconstruction error) and E06 One-Class SVM (`reports/anomaly_baselines.md`),
  trained on non-churners only: validation AP 0.283 / 0.282, ROC-AUC 0.502 / 0.506, near random
  (AP of random = 0.265). Not scored on the locked test split.
- One-class + contrastive learning (`reports/oneclass_contrastive.md`, 10-fold CV on
  train+val): the contrastive term prevents collapse but the best no-label variant reaches
  AP 0.31 vs 0.657 for XGBoost; Deep SAD and supervised contrastive do not beat XGBoost either.
- SupCon added to distillation (`reports/supcon_kd.md`, `make supcon-kd`, 10 CV folds, 5 seeds):
  seven variants, including teacher-guided positives, all within 0.002 AP of E07 (0.6722); none
  reaches 0.680. Distillation itself is what helps (+0.0076 AP over hard labels, 9/10 folds).
  Related published work is listed in `docs/RELATED_WORK.md`.
- Class imbalance study (`reports/imbalance.md`, `make imbalance`, 10 CV folds): class weights,
  focal loss, random over- and undersampling and SMOTE do not improve AP over the untreated
  network (all within 0.005; SMOTE lowest). They raise the raw probabilities (mean 0.38-0.44
  against a 0.265 churn rate) and worsen the uncalibrated Brier score, so the imbalance is
  handled by the metric, Platt calibration and the threshold instead. SMOTE applied before the
  split inflates the same network to AP 0.895.

## Fairness

Validation, exploratory (`reports/fairness_val.md`, v5 run, E07): gender TPR / FPR gaps are
inconclusive (CIs contain 0). SeniorCitizen FPR gap +0.18 [+0.09, +0.28] is **flagged**: senior
customers who do not churn are flagged more often at the global threshold. XGBoost `v1` had
+0.19 [+0.09, +0.29] on the same split, so the change of model did not change this. The pooled
validation + test table for `v1` (`reports/fairness_test.md`, n = 2113) confirms it: SeniorCitizen FPR gap
**+0.16 [+0.09, +0.23], flagged**; selection-rate gap +0.22. Gender gaps stay inconclusive. The
table is report-only and does not change the model; review offers to senior customers by hand.

## Explanations

SHAP on the raw logit scaled by the Platt slope, so contributions sum to `logit(churn_score)`.
LR: `LinearExplainer`; XGBoost: `TreeExplainer`; MLP: `PermutationExplainer(seed=42)` (the
GradientExplainer default did not meet the residual bound on the pinned versions). Contributions
describe the model, not causes.

Report (`make shap`, `reports/shap_report.md`, validation split, v5): summary (beeswarm),
dependence for tenure and monthly charges, and a senior vs non-senior comparison.

- Top drivers by mean |SHAP|: Contract 0.62, tenure 0.43, InternetService 0.25, TotalCharges
  0.22, MonthlyCharges 0.19. (XGBoost `v1`: Contract 0.80, tenure 0.43, InternetService 0.21.)
- Tenure pushes risk up until about month 26.
- Customers who did not churn: seniors' scores are higher mainly through Contract (+0.19),
  InternetService (+0.15) and MonthlyCharges (+0.11). The model does not use age; the FPR gap
  comes from seniors more often having month-to-month contracts, fiber and higher bills.

`/ui` shows the same SHAP values per customer as a waterfall for the care team.

Actions from SHAP: for medium and high risk, `/predict` takes the strongest reason that raises
the risk and that the company can act on (Contract, tenure, TechSupport, OnlineSecurity,
MonthlyCharges, InternetService, PaymentMethod) and maps it to an action; it returns that feature
as `main_reason`. Low risk, neural bundles and customers with no actionable reason use the fixed
rules. This applies to the current production model: PermutationExplainer takes about 0.1 s per
customer for E07, more than the whole 100 ms latency budget, so with `v5` every `/predict` action comes from the rules and `main_reason` is
empty, while `/explain` and `/ui` still return SHAP. With XGBoost `v1` the SHAP-based actions
cost nothing measurable (load-test p95 83.2–92.7 ms over runs vs 84.2 ms before). `v5` load
test: p95 91.6 ms (target < 100 ms). When a second actionable reason also raises the risk, `/predict` returns it as
`second_action` / `second_reason` (for example: longer contract, then tech support). The actions
remain hypotheses: their effect on retention is not measured; an A/B test and an uplift model
would be the next step.

## Data privacy

What the system holds, and what it does with it. Each point is enforced in code or config, not
only promised here.

| Data | Where | Protection |
| --- | --- | --- |
| Raw dataset (`customerID`, 17 service and billing fields, `gender`, `SeniorCitizen`, `Churn`) | `data/raw/`, local only | Public IBM sample with no names, phone numbers, addresses or payment details. Not committed (`.gitignore`), downloaded by `make data` and checked against the SHA-256 in `data/manifest.json`. |
| Model inputs | bundle, `/predict` | Data minimisation: only the 17 service and billing fields. `customerID`, `gender` and `SeniorCitizen` are never model inputs (`audit_only` in `configs/schema.yaml`). The request schema uses `extra="forbid"` (`api/schemas.py`), so the API rejects any extra field, including an ID or a protected attribute. |
| Protected attributes | `reports/fairness_*.md` | `gender` and `SeniorCitizen` are read only by the offline fairness audit, which publishes group rates, never rows. |
| API responses | `/customers`, `/ui` | `api/customers.py` never returns `gender`, `SeniorCitizen` or the churn label. |
| Request logs | API container | The API does not log request bodies; it logs only which bundle it loaded. The uvicorn access log records paths, so `GET /customers/{id}` leaves a customer ID in the container log. |
| Metrics | Prometheus, Grafana | Labels are low-cardinality categories only (risk level, contract, tenure band, model version), never a customer ID (`api/metrics.py`). Drift is measured on binned histograms, not stored rows. |
| Retrain data | `data/incoming/`, `splits/teacher_tabicl_retrain.json` | Not committed (`.gitignore`). The demo file is sampled from the training split under new IDs (simulated). |
| Experiments | MLflow (`mlruns/`) | Parameters, metrics and bundles only; no customer rows are logged. Not committed. |
| Secrets | `.env` | The Telegram bot token lives in `.env` (not committed); `.env.example` holds placeholders. |

Gaps and what production would need:

- No authentication or TLS; port 8000 is published on all interfaces by `docker-compose.yml`.
  A real deployment needs a gateway with login, HTTPS and role-based access (only the retention
  team sees `/customers` and `/ui`).
- The access log should be turned off or have IDs masked, and logs need a retention limit.
- Real customer data would need a lawful basis and a stated purpose (retention outreach),
  pseudonymised IDs, a retention period, and a way to honour deletion and opt-out requests
  (for example under GDPR or Vietnam's Law on Personal Data Protection, in force since 1 January 2026, and Decree 356/2025). Customers who
  opt out of marketing must be removed from the call list before scoring.
- The dataset is a public sample; nothing here has been checked against a real company's
  consent records.

## Ethical considerations

| Risk | Who is affected | What the system does | What remains |
| --- | --- | --- | --- |
| Unequal errors | Senior customers who do not churn are flagged more often (FPR gap +0.18 [+0.09, +0.28], v5, validation) | Measured and reported (`reports/fairness_val.md`); the model never sees age; the retrain gate rejects a model whose senior FPR gap grows by more than 0.05 (`src/churn/retrain.py`) | No group-specific threshold, because the extra flags lead to an offer, not a penalty. Offers to seniors are reviewed by hand. |
| Proxy discrimination | Groups linked to contract type, fiber or bill size | SHAP shows the senior gap comes from Contract, InternetService and MonthlyCharges, not from a hidden age signal | These are legitimate business drivers, but they still correlate with age; the audit is repeated for every retrained model. |
| Unfair treatment by score | Customers not flagged get no offer | The score only orders who is called first; it is used for retention offers only | Not for pricing, credit, service level or any negative action (stated in Intended use). |
| Manipulative outreach | Customers who are called | Suggested actions are concrete service offers (longer contract, tech support, auto-pay) shown with their reason | Action texts come from a fixed rule table (`src/churn/rules.py`), not generated text; the effect of an action on the customer is not measured (needs an A/B test). |
| Automation without oversight | Everyone scored | Human in the loop: the care team decides whom to call; a person promotes every retrained model; deploys roll back on a failed smoke test | Accuracy after deployment is not measured because outcomes are not fed back; only drift is monitored. |
| Over-trust in explanations | Care team | `/ui` states under every SHAP waterfall that the values are contributions to the prediction, not causes of churn | Staff need a short briefing that a reason is a model signal, not a fact about the customer. |
| Misleading performance claims | Readers of reports and slides | Test split locked and scored once; E07 vs XGBoost reported with corrected intervals that contain 0; business figures marked as assumptions | — |

## Limitations

Snapshot data, not a 30-day forecast; one validation split and in-sample calibration Brier;
duplicate feature rows across splits; retention suggestions are unproven hypotheses. E07 is not
shown to beat XGBoost and has no test-split result; its `/predict` actions are rule-based; and
retraining it calls the TabICL teacher for new customers (about 30 s per 500 rows). Input and score drift
are monitored against the training reference (PSI, alert above 0.2); accuracy after deployment is
not, because outcomes are not fed back. Retrained models pass a gate (AP, senior FPR gap, golden
rows) and are promoted by a person.
