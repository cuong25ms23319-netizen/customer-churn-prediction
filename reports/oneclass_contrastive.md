# One-class + contrastive learning for churn (research)

Research only; nothing here changes the serving model.
Script: `scripts/oneclass_contrastive.py` (`make oneclass-cl`).
Per-fold numbers: `reports/oneclass_contrastive_folds.csv`.

Question: E05/E06 showed that one-class learning (train on non-churners, flag the odd ones) is
near random here. A common proposal is to add a contrastive loss so the one-class network keeps
useful information instead of collapsing: L = L_OC + λ·L_CL. Does that help?

## Protocol

- Same folds as `reports/dl_research.md`: 2 × stratified 5-fold CV on train + val
  (5,986 rows, 26.5% churn). The locked test split is never loaded.
- XGBoost is refit inside this script; its per-fold AP matches `dl_research_folds.csv`
  (max difference 0.0e+00).
- One-class models see only the non-churners of the fitting rows and no labels; they train a
  fixed 60 epochs. λ ∈ {0.1, 1, 10} are all reported because, without labels, there is
  no honest way to choose λ.
- Encoder: MLP 45 → 128 → 64 → 32 (LeakyReLU). Contrastive loss: InfoNCE (SimCLR), τ = 0.5.
  Views: **SCARF** (60% of the 20 raw features replaced by another customer's value) or
  **gentle** (Gaussian noise σ = 0.1 on the 6 scaled numeric columns; Contract etc. untouched).
- AP of a random ranking = churn rate = 0.265.

## 1. One-class, no churn labels

| Model | AP | AP sd | ROC-AUC | Positive control AUC | Spread | Δ AP vs XGBoost |
| --- | --- | --- | --- | --- | --- | --- |
| Joint L_OC + 1·L_CL, gentle views | 0.313 | 0.050 | 0.581 | 0.469 | 6.55 | −0.344 |
| Joint L_OC + 10·L_CL, SCARF views | 0.296 | 0.078 | 0.554 | 0.335 | 6.85 | −0.361 |
| Two-stage: contrastive (gentle) then OC-SVM | 0.284 | 0.029 | 0.531 | 0.257 | 1.45 | −0.373 |
| Joint L_OC + 10·L_CL, gentle views | 0.278 | 0.054 | 0.501 | 0.504 | 11.72 | −0.379 |
| Deep SVDD with bias + learned centre (collapse-prone) | 0.276 | 0.018 | 0.512 | 1.000 | 0.01 | −0.381 |
| Two-stage: contrastive (SCARF) then OC-SVM | 0.276 | 0.015 | 0.517 | 0.271 | 0.97 | −0.381 |
| OC-SVM on raw features (E06 recipe) | 0.273 | 0.009 | 0.492 | 0.954 | – | −0.383 |
| Two-stage: contrastive (SCARF) then kNN | 0.269 | 0.028 | 0.498 | 0.979 | 0.97 | −0.388 |
| Joint L_OC + 1·L_CL, SCARF views | 0.266 | 0.022 | 0.516 | 0.519 | 2.26 | −0.390 |
| Deep SVDD (L_OC only) | 0.263 | 0.019 | 0.481 | 1.000 | 0.02 | −0.394 |
| Joint L_OC + 0.1·L_CL, gentle views | 0.262 | 0.019 | 0.486 | 1.000 | 0.02 | −0.395 |
| Joint L_OC + 0.1·L_CL, SCARF views | 0.258 | 0.021 | 0.466 | 1.000 | 0.02 | −0.399 |
| Two-stage: contrastive (gentle) then kNN | 0.248 | 0.022 | 0.461 | 0.840 | 1.45 | −0.409 |
| kNN distance on raw features | 0.236 | 0.008 | 0.454 | 0.993 | – | −0.421 |

*Positive control*: ROC-AUC at separating held-out non-churners from the same rows with every
feature shuffled independently (customers that do not exist). *Spread*: RMS distance of the
test embeddings to their mean, divided by the length of the mean; near 0 means every customer
is mapped to almost the same point (collapse).

## 2. Churn labels used

| Model | AP | AP sd | ROC-AUC | Δ AP vs XGBoost | Folds beating XGBoost |
| --- | --- | --- | --- | --- | --- |
| XGBoost + MLP(BCE+SupCon) blend | 0.663 | 0.021 | 0.849 | 0.006 | 9 / 10 |
| XGBoost + MLP(BCE) blend | 0.663 | 0.021 | 0.849 | 0.006 | 8 / 10 |
| XGBoost (E02 settings) | 0.657 | 0.023 | 0.847 | 0.000 | – |
| MLP, BCE + 1·SupCon | 0.654 | 0.017 | 0.845 | −0.002 | 4 / 10 |
| Deep SAD + 1·L_CL | 0.653 | 0.020 | 0.841 | −0.004 | 3 / 10 |
| MLP, BCE + 0.1·SupCon | 0.651 | 0.017 | 0.845 | −0.006 | 2 / 10 |
| Deep SAD | 0.651 | 0.021 | 0.840 | −0.006 | 3 / 10 |
| MLP, BCE only | 0.650 | 0.018 | 0.844 | −0.006 | 3 / 10 |

Effect of the SupCon term alone (paired by fold): MLP 0.0007 (SE 0.0016); inside the XGBoost
blend 0.0001 (SE 0.0009).

## 3. Few labels: where contrastive pre-training can pay

SCARF encoder trained on all fitting rows *without* labels, then logistic regression on n
labelled customers (10 random draws per fold, 100 fits per cell).

| Labelled customers | Logistic regression | SCARF encoder + logistic | XGBoost (small, untuned) |
| --- | --- | --- | --- |
| 40 | 0.528 ± 0.061 | 0.515 ± 0.063 | 0.518 ± 0.061 |
| 100 | 0.555 ± 0.046 | 0.568 ± 0.041 | 0.553 ± 0.042 |
| 200 | 0.587 ± 0.036 | 0.600 ± 0.035 | 0.592 ± 0.031 |
| 500 | 0.622 ± 0.027 | 0.624 ± 0.027 | 0.622 ± 0.025 |
| 1000 | 0.641 ± 0.025 | 0.637 ± 0.024 | 0.640 ± 0.025 |

## What this says

1. **Contrastive learning does stop the collapse, but it does not find churners.** Deep SVDD
   alone has spread 0.02; with λ = 1 the spread grows by two orders of magnitude. The best
   one-class variant reaches AP 0.313 (ROC-AUC 0.581), against 0.657 for XGBoost. That
   best row was picked after seeing the scores, so it is optimistic; its fold-to-fold sd is
   large.
2. **The two losses pull against each other.** L_OC pulls normal customers together, InfoNCE
   spreads them over the sphere. The contrastive variants lose much of their ability to spot
   impossible customers (positive control falls from about 1.0 to about 0.5), the conflict
   described by Sohn et al. (ICLR 2021) and Reiss & Hoshen (AAAI 2023).
3. **Churners are not anomalies.** Among the 5,986 train + val customers, those with a
   month-to-month contract and ≤ 12 months of tenure: 873 churned and 813 stayed. A
   detector of unusual customers cannot separate two groups that look the same.
4. **Labels win.** Deep SAD (one-class with labels) and every supervised model land at
   0.65–0.66. A supervised contrastive term adds nothing measurable on top of BCE here.
5. **Contrastive pre-training helps only with very few labels**: with 100–200 labelled
   customers it adds about +0.01 AP over plain logistic regression; from 500 labels on the gain
   is gone. Even 40 labelled customers beat every unlabelled one-class model by a wide margin.

Decision: keep XGBoost (E02). One-class + contrastive stays a documented negative result.

Limits: one small encoder and fixed settings, no deep tuning; one seed per fold; tabular
augmentations are hand-made (no standard equivalent of image crops).

## References

- Ruff et al., Deep One-Class Classification, ICML 2018 (Deep SVDD, collapse conditions).
- Ruff et al., Deep Semi-Supervised Anomaly Detection, ICLR 2020 (Deep SAD).
- Sohn et al., Learning and Evaluating Representations for Deep One-Class Classification,
  ICLR 2021 (two-stage; uniformity of contrastive features hurts one-class).
- Reiss & Hoshen, Mean-Shifted Contrastive Loss for Anomaly Detection, AAAI 2023.
- Bahri et al., SCARF: Self-Supervised Contrastive Learning using Random Feature Corruption,
  ICLR 2022.
- Khosla et al., Supervised Contrastive Learning, NeurIPS 2020.
- Han et al., ADBench: Anomaly Detection Benchmark, NeurIPS 2022 (a few labels beat
  unsupervised detectors).
