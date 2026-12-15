# Deep learning research: can a neural network beat XGBoost here?

Research only. Nothing here changes the serving model. Script: `scripts/dl_benchmark.py`
(`make dl-research`, about 3 minutes on 12 CPU cores). Raw numbers: `reports/dl_research.csv`,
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

| Key | Model | Why it is a candidate |
| --- | --- | --- |
| `mlp_base` | Current E03 MLP (64-32, dropout 0.2) | Baseline |
| `mlp_plr` | MLP 256-256 + periodic numeric embeddings (PLR) | Numeric embeddings are the cheapest proven upgrade for MLPs on tabular data (Gorishniy et al., 2022) |
| `tabm` | TabM: 16 weight-sharing MLPs (BatchEnsemble) + PLR | Best tabular DL model in the TabM paper (ICLR 2025); top tier on TabArena |
| `ftt` | FT-Transformer (d=64, 3 layers) | The standard attention model for tables |
| `xgb+tabm`, `xgb+lr`, `xgb+tabm+lr` | Mean of z-scored logits | Blending trees and neural nets is the usual way to beat both |

All are implemented in plain PyTorch inside the script: no new dependency, no download.

## Results (10 folds)

| Model | AP mean | AP std | ROC-AUC | Δ AP vs XGB | SE of Δ | Folds beating XGB | Fit time / fold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xgb + tabm + lr | **0.668** | 0.025 | 0.850 | +0.011 | 0.004 | **10 / 10** | sum of parts |
| xgb + lr | 0.666 | 0.025 | 0.850 | +0.009 | 0.004 | 9 / 10 | sum of parts |
| xgb + tabm | 0.666 | 0.025 | 0.849 | +0.009 | 0.004 | 9 / 10 | sum of parts |
| MLP-PLR | 0.665 | 0.026 | 0.847 | +0.008 | 0.005 | 6 / 10 | 0.5 s |
| TabM | 0.663 | 0.025 | 0.847 | +0.006 | 0.005 | 5 / 10 | 18 s |
| XGBoost (E02 settings) | 0.657 | 0.023 | 0.847 | 0 | – | – | 0.05 s |
| Logistic regression | 0.656 | 0.024 | 0.847 | −0.001 | 0.004 | 3 / 10 | < 0.01 s |
| MLP base (E03) | 0.654 | 0.017 | 0.844 | −0.003 | 0.004 | 3 / 10 | 2.5 s |
| FT-Transformer | 0.653 | 0.018 | 0.844 | −0.004 | 0.005 | 6 / 10 | 51 s |

## What this says

1. **The best single neural nets (MLP-PLR, TabM) tie XGBoost.** Their +0.006 to +0.008 is under
   two standard errors and they win only 5–6 of 10 folds. Upgrading the MLP with numeric
   embeddings closes the gap that E03/E04 showed, but does not open a new one.
2. **FT-Transformer is not worth it here**: slowest (≈1,000× XGBoost) and no better than the plain
   MLP. With 6k rows and 20 features attention has little to learn.
3. **Blending is the only consistent gain**: XGB + TabM + LR beats XGBoost on all 10 folds,
   +0.011 AP (≈2.5 SE). Most of it already comes from XGB + LR (+0.009), so the gain is from
   mixing a smooth model with trees, not from deep learning as such.
4. **Ceiling**: every model sits in 0.65–0.67 AP. The limit is the information in 20 features,
   not model capacity.

## Recommendation

- **Keep XGBoost (E02) as the serving champion.** A +0.01 AP gain is at the champion rule's
  `tie_margin` (0.01), and the blend would cost exact SHAP explanations (TreeExplainer), a second
  model in the bundle and slower `/explain`.
- **Replace E03/E04 with MLP-PLR as the deep learning experiment** if the deep learning row in the
  report is kept: same cost as today, and it matches XGBoost instead of trailing it.
- **If a blend is ever wanted**, start with XGB + LR (+0.009, 9/10 folds, both explainable), not a
  neural net.
- **Not tried**: TabPFN and other tabular foundation models. They need a model-weight download,
  newer versions (2.5+) are licensed for non-commercial use only, and CPU inference is limited to
  small row counts. Worth a look only if the licence fits.

## References

- Gorishniy et al., *On Embeddings for Numerical Features in Tabular Deep Learning*, NeurIPS 2022.
- Gorishniy et al., *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*,
  ICLR 2025 (arXiv 2410.24210).
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), NeurIPS 2021.
- Erickson et al., *TabArena: A Living Benchmark for Machine Learning on Tabular Data*,
  arXiv 2506.16791.
