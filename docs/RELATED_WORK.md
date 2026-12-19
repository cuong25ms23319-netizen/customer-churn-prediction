# Related work and what this project adds

Short map of the published work closest to this project, checked on 2026-12-19. Entries marked
(abstract) were read from the arXiv page only; check the full paper before citing a number.

## Closest papers

| Paper | What it does | How this project relates |
| --- | --- | --- |
| Roy, "The Hidden Costs of 99% Accuracy: A Trustworthiness Audit of the Telco Customer Churn Benchmark", arXiv:2610.00118, Sep 2026 (abstract) | Audits the same IBM Telco data. SMOTE before the split inflates churn F1 by 13 points (0.574 clean, 0.706 leaky); class weighting does not inflate. Recommends calibration audits and cost-based thresholds. | Same finding as `reports/imbalance.md` (F1 0.63 clean, 0.84 leaky; AP 0.66 to 0.90). The leak itself is therefore not a new result. This project adds AP and ROC-AUC, six imbalance methods on one neural network, and a deployed model. |
| Tanna et al., "Pocket Foundation Models: Distilling TFMs into CPU-Ready Gradient-Boosted Trees", arXiv:2605.18654, May 2026 (abstract) | Distils tabular foundation models (TabICLv2, TabPFN v2.6 and others) into XGBoost, CatBoost, LightGBM and MLP students with out-of-fold teacher labels, on 153 datasets. Tree students keep 96.5% of the teacher's ROC-AUC; MLP students 92%. | Same recipe as E07 (out-of-fold TabICL scores, small student). Their MLP student is weaker than their tree students; here the MLP-PLR ensemble matches the teacher (ROC-AUC 0.8523 vs 0.8527) and equals the distilled XGBoost (0.8522), on one dataset. |
| Fakoor et al., "Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation", NeurIPS 2020, arXiv:2006.14284 | Distils AutoGluon ensembles into single models on 30 datasets. | The general idea of tabular distillation that E07 follows. |
| Dissanayake and Dutta, "TabDistill", arXiv:2511.05704, 2025 (abstract) | Distils TabPFN into very small networks for few-shot classification. | Same direction, different setting (few-shot). |

## Building blocks

- Knowledge distillation: Hinton, Vinyals, Dean, 2015.
- Periodic embeddings for numeric features (PLR): Gorishniy, Rubachev, Babenko, 2022.
- Deep ensembles (averaging networks trained with different seeds): Lakshminarayanan, Pritzel,
  Blundell, 2017.
- Supervised contrastive learning: Khosla et al., 2020.
- Oversampling before cross-validation inflates results: Santos et al., 2018; Vandewiele et al.,
  2021 (both as cited by later reviews; not read here).

## What is and is not new here

Not new: distilling a tabular foundation model into a small student, and the SMOTE-before-split
leak on Telco. Both were published in 2026.

What this project contributes:

1. An independent replication of both results on the same data, with fold-level numbers and
   corrected intervals.
2. An MLP student that keeps the teacher's quality on this dataset, where the larger study found
   MLP students weaker than tree students.
3. Four controlled negative results around the 0.672 AP / 0.852 ROC-AUC level: fine-tuning the
   teacher, one-class and contrastive pre-training, six imbalance methods, and SupCon added to
   distillation (`reports/finetune_tabicl.md`, `oneclass_contrastive.md`, `imbalance.md`,
   `supcon_kd.md`).
4. The whole thing running as a service: API, monitoring, rollback, retraining with a gate.

## Is it publishable?

As an empirical or case-study paper for a student or regional venue, yes, after:

1. adding 3 to 5 more churn datasets (one dataset of 7,043 rows is not enough);
2. scoring v5 once on the locked test split;
3. adding tuned CatBoost and LightGBM baselines;
4. positioning it against the two 2026 papers above as a replication with a deployed system.

A claim of a new method or of beating gradient boosting is not supported by the results.
