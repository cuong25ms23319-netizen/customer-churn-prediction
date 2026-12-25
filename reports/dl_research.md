# Deep learning research: can a neural network beat XGBoost here?

Research only. Nothing here changes the serving model. Script: `scripts/dl_benchmark.py`
(`make dl-research`, about 3 minutes on 12 CPU cores; about 15 minutes with the pretrained models). Raw numbers: `reports/dl_research.csv`,
per fold: `reports/dl_research_folds.csv`.

## Why re-run this

E03/E04 (plain MLP, 64-32) scored 0.656 / 0.650 val AP against 0.668 for XGBoost, but on a single
1,056-row validation split, where one bootstrap standard error of AP is about 0.03. A 0.01 gap on
that split cannot separate models. This study uses a protocol that can.

## Protocol

- Data: train + val only (5,986 rows, 26.5% churn). The locked test split is never loaded into any
  model.
- 2 × stratified 5-fold CV = 10 scored folds. Inside each training fold, 15% is held out for early
  stopping, so the scored fold is never seen while fitting.
- Same preprocessor as production (45 columns, fit on the fitting rows only), same imbalance
  handling (`pos_weight` / `scale_pos_weight`), same XGBoost settings as `configs/train.yaml`.
- Metric: average precision (AP). Differences are paired by fold; SE = std of the paired
  difference / √10.

## Candidates (chosen from the 2024–2025 tabular-DL literature)

Trained from scratch (plain PyTorch inside the script, no extra dependency):

| Key | Model | Why it is a candidate |
| --- | --- | --- |
| `mlp_base` | Current E03 MLP (64-32, dropout 0.2) | Baseline |
| `mlp_plr` | MLP 256-256 + periodic numeric embeddings (PLR) | Cheapest proven upgrade for MLPs on tables (Gorishniy et al., 2022) |
| `tabm` | TabM: 16 weight-sharing MLPs (BatchEnsemble) + PLR | Best trained tabular DL model in the TabM paper (ICLR 2025) |
| `ftt` | FT-Transformer (d=64, 3 layers, 4 heads) | The standard attention model for tables |

Pretrained tabular transformers (foundation models, in-context learning, no gradient training):

| Key | Model | Notes |
| --- | --- | --- |
| `tabpfn_v2` | TabPFN v2 classifier, default settings | Weights: Prior Labs License (Apache 2.0 + attribution). Newer TabPFN 2.5+ weights are non-commercial, so they were not used |
| `tabicl` | TabICL classifier (v2 checkpoint), default settings | Weights from Hugging Face `jingang/TabICL` |

Both get exactly the same fitting rows as the trained models (the 15% early-stopping slice is
unused, so they see slightly less data than they could). Inputs: the 6 numeric columns plus the
14 categoricals as integer codes. They are optional: the script runs them only if `tabpfn` and
`tabicl` are installed, which `requirements.txt` does not do.

Blends: mean of z-scored logits.

## Results (10 folds)

| Model | AP mean | AP std | ROC-AUC | Δ AP vs XGB | SE of Δ | Folds beating XGB | Time / fold (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TabPFN v2 + TabICL | **0.673** | 0.026 | 0.852 | **+0.017** | 0.004 | **10 / 10** | sum of parts |
| **TabPFN v2** | **0.673** | 0.026 | 0.852 | **+0.017** | 0.004 | **10 / 10** | 123 s |
| **TabICL** | 0.673 | 0.024 | 0.852 | +0.016 | 0.004 | 10 / 10 | 31 s |
| XGB + TabPFN + TabICL | 0.671 | 0.025 | 0.852 | +0.014 | 0.004 | 10 / 10 | sum of parts |
| XGB + TabPFN | 0.669 | 0.025 | 0.851 | +0.013 | 0.004 | 10 / 10 | sum of parts |
| XGB + TabM + LR | 0.668 | 0.025 | 0.850 | +0.011 | 0.004 | 10 / 10 | sum of parts |
| XGB + LR | 0.666 | 0.025 | 0.850 | +0.009 | 0.004 | 9 / 10 | sum of parts |
| XGB + TabM | 0.666 | 0.025 | 0.849 | +0.009 | 0.004 | 9 / 10 | sum of parts |
| MLP-PLR | 0.665 | 0.026 | 0.847 | +0.008 | 0.005 | 6 / 10 | 0.6 s |
| TabM | 0.663 | 0.025 | 0.847 | +0.006 | 0.005 | 5 / 10 | 21 s |
| XGBoost (E02 settings) | 0.657 | 0.023 | 0.847 | 0 | – | – | 0.07 s |
| Logistic regression | 0.656 | 0.024 | 0.847 | −0.001 | 0.004 | 3 / 10 | < 0.01 s |
| MLP base (E03) | 0.654 | 0.017 | 0.844 | −0.003 | 0.004 | 3 / 10 | 4 s |
| FT-Transformer | 0.653 | 0.018 | 0.844 | −0.004 | 0.005 | 6 / 10 | 52 s |

Times include fitting and scoring about 1,200 rows; TabPFN/TabICL ran with 2 CPU threads each.

## What this says

1. **Pretrained transformers have the highest AP.** TabPFN v2 and TabICL score about +0.016 AP
   above the single-seed XGBoost and are ahead on all 10 folds, with no tuning. The fold-paired
   SE in the table ignores that folds share training rows; with the Nadeau-Bengio correction
   the 95% interval for TabICL is about [-0.003, +0.034], so the gain is likely but not
   established. Against a tuned or seed-averaged XGBoost it shrinks to about +0.005
   (`reports/distillation.md`).
2. **Transformers trained from scratch do not help.** FT-Transformer is last and about 750x
   slower than XGBoost; it has roughly 4,000 rows per fold to learn from.
3. **The best trained neural nets (MLP-PLR, TabM) tie XGBoost** (+0.006 to +0.008, 5-6 of 10
   folds).
4. **Adding XGBoost to TabPFN does not help** (0.669 vs 0.673, a difference inside the noise).
5. **The ceiling is low for everyone**: 0.65-0.67 AP.

## What was done with it

This study recommended keeping XGBoost for the API and using TabPFN for batch scoring. The
follow-up (`reports/distillation.md`) found a way to keep the foundation model's level at
serving speed: TabICL scores the training rows out-of-fold, and an MLP with periodic embeddings
learns those scores. That student is experiment E07 and the production model. XGBoost (E02)
stays as the baseline and the rollback target. TabICL was preferred to TabPFN v2 as the teacher
because its code is BSD-3-Clause and the two score the same here.

Single-request latency of TabICL was measured later (`reports/teacher_latency.md`: p95 37.7 s per
customer on one CPU thread, against 6.3 ms for the distilled student); TabPFN's was not. None of
the models in this file were scored on the locked test split.

## How to reproduce

```bash
make dl-research                      # trained models only (project venv)
uv venv /tmp/fm && uv pip install -p /tmp/fm/bin/python tabpfn tabicl xgboost pandas pyyaml scikit-learn
/tmp/fm/bin/python scripts/dl_benchmark.py 2   # adds TabPFN v2 + TabICL (downloads weights)
```

On macOS, torch and xgboost load different OpenMP runtimes, so importing them in the wrong order
segfaults. The script therefore runs the pretrained models in their own processes.

## References

- Hollmann et al., *Accurate predictions on small data with a tabular foundation model* (TabPFN v2),
  Nature, 2025.
- Qu et al., *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*, ICML 2025.
- Gorishniy et al., *On Embeddings for Numerical Features in Tabular Deep Learning*, NeurIPS 2022.
- Gorishniy et al., *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*,
  ICLR 2025 (arXiv 2410.24210).
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), NeurIPS 2021.
- Erickson et al., *TabArena: A Living Benchmark for Machine Learning on Tabular Data*,
  arXiv 2506.16791.
