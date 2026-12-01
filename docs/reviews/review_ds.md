# Data Science review — SOLUTION_PROPOSAL.md (data + modeling only)

Reviewed 2026-11-29. Scope: validation, split, preprocessing, features, E00–E04, imbalance, threshold, calibration, SHAP, fairness, targets. Nothing was run; dataset facts are from the public IBM Telco schema and noise estimates are back-of-envelope. The simple scope (no SMOTE / HPO / OOF / Postgres) is accepted as is.

Consistency checks that pass: 21 raw − `customerID`/`gender`/`SeniorCitizen`/`Churn` = 17 request fields = 3 numeric + 14 categorical. One-hot of the 14 categoricals with no `drop` = 39 columns, + 6 numeric = **45** exactly. Split sizes 4930/1056/1057 sum to 7043. `scale_pos_weight` 5174/1869 = 2.77. Senior counts in the fairness row are plausible.

## 1. Findings

| ID | Sev | Issue | Concrete fix |
| --- | --- | --- | --- |
| F1 | blocker | Bundle contract (3 files, metadata fields) has no calibration parameters and no SHAP background. API cannot return a calibrated `churn_score`, and `/explain` for LR/MLP needs background rows while the API container does not mount `./data`. The contract is frozen in week 1 by the fixture bundle. | Add `calibration: {method: "platt", a, b}` to `metadata.json`; add 4th file `background.npy` (100 transformed train rows, float32, seed 42; written for every model type). |
| F2 | major | Fairness is computed on validation + test pooled, and the fairness table is due week 2, but test is "run exactly once" in week 4. "If gap → ablation / revisit model" also means acting on test data. | Week 2: fairness on validation only, labelled exploratory. Week 4: pooled val+test table produced inside the single test run, report-only. Any mitigation after that goes to limitations, not into v1. |
| F3 | major | Threshold rule "smallest threshold with recall ≥ 0.70 and precision ≥ 0.50" lands exactly on the precision = 0.50 boundary, so the test-set precision target fails about half the time by construction. | Among thresholds meeting both constraints on validation, take the one with max F1 (tie → higher threshold). Fallback unchanged (global max F1). Report the feasible interval `[t_lo, t_hi]`. |
| F4 | major | Risk bands (low < 0.35, high ≥ 0.65) are unrelated to the selected threshold. With calibrated scores at 26.5% prevalence the threshold will probably be near 0.30, so a flagged customer would be labelled "low". "Finalise from validation" gives no rule. | Derive bands from validation: `low < threshold ≤ medium < threshold_high ≤ high`, `threshold_high = max(threshold, P90 of calibrated validation scores)`. Store both in metadata. Ties "high" to the lift@10% target. |
| F5 | major | Validation checks 1 and 6 conflict: check 1 requires `TotalCharges` to parse as numeric, check 6 allows the 11 blank strings (`" "`). A literal implementation stops the pipeline on the real file. | Read all columns as `str`; strip; blank is legal only when `tenure == 0` (→ 0.0), any other non-parsable value fails. The negative test must use a non-blank token (e.g. `"abc"`). |
| F6 | major | The 3 engineered features live in code, not in `preprocessor.joblib`, while `IMAGE_TAG` and `MODEL_VERSION` are released independently. A later change to `features.py` silently skews an old bundle. | `metadata.json` gets `feature_version: 1` and `golden: [{input, churn_score}]` (5 validation rows). `load_bundle` recomputes them and fails (→ `/ready` 503) if any differs by > 1e-5. |
| F7 | major | "Prove the features help" via a 2×2 validation table: AP standard error on 1,056 rows (≈280 positives) is roughly 0.025, and the 0.01 equivalence margin is well inside that. A null or negative delta is the likely outcome. | Rename to "feature ablation". Report ΔAP with a paired bootstrap CI (same resamples, 1,000×) on validation. "No measurable gain" is an accepted result; keep the features anyway for the SHAP narrative. State that 0.01 is a tie-break convention, not a significance test. |
| F8 | major | SHAP explains the raw class-weighted logit, but the API returns the Platt-calibrated score, so contributions do not sum to the displayed score. | Platt is affine on the logit: return `phi = a * phi_raw`, `base = a * base_raw + b`. Then `base + sum(phi) = logit(churn_score)`. |
| F9 | major | "Sum SHAP by prefix (`Contract_*`)" is not parseable: ColumnTransformer names are `cat__Contract_Month-to-month`, and `total_services`, `support_services`, `charge_ratio` contain underscores. | Build the column→feature map from `OneHotEncoder.categories_` (see `feature_groups`), never from string splitting. Aggregate = sum within group, then abs, then mean for global. |
| F10 | minor | Platt, threshold, early stopping and model selection on one validation set. Not leakage: test stays untouched, and Platt has 2 parameters on 1,056 rows, so its in-sample optimism is negligible. Real effects: (a) the "Brier after calib." validation column is in-sample; (b) XGBoost/MLP pick their best iteration on validation and LR does not, biasing validation AP toward them by an amount comparable to the 0.01 margin; (c) threshold metrics regress on test. | Keep the design. Fix the order: select model on raw-score AP → fit Platt on validation logits → select threshold on calibrated validation scores. Label validation Brier "in-sample". All targets are judged on test only. Champion is never changed after the test run. |
| F11 | minor | `charge_ratio` is undefined when `TotalCharges == 0` and `tenure > 0` (possible via API): division by zero → inf → clipped to 2.0, a fake "price increase" signal. | `charge_ratio = 1.0` when `tenure == 0` or `TotalCharges <= 0`; else formula, then clip [0.5, 2.0]. |
| F12 | minor | `GradientExplainer` is stochastic and only approximately additive; `/explain` would return different values for the same input. Output shape also differs by shap version. | `model.eval()`, `shap_values(x, nsamples=200, rseed=42)`, squeeze trailing dim. Report the additivity residual instead of asserting exactness for MLP. |
| F13 | minor | XGBoost early stopping leaves 400 trees in the booster with `best_iteration` set; `predict` and `TreeExplainer` may not use the same tree count. | After early stopping, refit `XGBClassifier(n_estimators=best_iteration + 1)` with the same seed and no eval set; assert validation predictions match to 1e-6. Export the refit model. |
| F14 | minor | Candidate set and exported seed are undefined: "class weight for all three models" vs unweighted E03; MLP has 3 seeds. | Candidates: E01, E02, E03, E04. MLP compared by mean validation AP over 3 seeds. Exported MLP weights are always seed 42 (declared up front, not best-of-3). E03 vs E04 is reported as the weighting ablation. |
| F15 | minor | Targets with thin margin: Brier ≤ 0.14 (typical on this data ≈ 0.135–0.14; test SE ≈ 0.006) and lift@10% ≥ 2.5 (ceiling 3.77; typical ≈ 2.6–2.8; only ~106 test rows in the top decile). | Set Brier ≤ 0.145 and add Brier skill score vs prior (0.195) ≥ 0.25. Keep lift ≥ 2.5 but judge with its CI. Define "met" = test point estimate meets target; always print the CI. |
| F16 | minor | Wording: "four experiments" vs five IDs; "Platt mandatory" (review section) vs "if calibration is dropped rename to `risk_score`" (API section); "≈45 dims" is only guaranteed if categories are fixed. | Say "E00 baseline + 4 experiments". Calibration is mandatory; delete the rename fallback. Pass explicit `categories=` to the encoder and assert `input_dim == 45`. |
| F17 | minor | Rows identical after dropping `customerID` exist in this dataset (a few dozen, count to be confirmed) and can straddle train/test. | Do not deduplicate (they are distinct customers). Log the count in `manifest.json` and mention it in limitations. |
| F18 | minor | E00 has no meaningful threshold row; imputers in the ColumnTransformer never fire (validation rejects NaN, Pydantic requires all fields). | Report E00 threshold metrics as "n/a". Keep the imputers as a guard, do not make API fields optional. |

## 2. Implementation decisions

### 2.1 Columns and schema (`configs/schema.yaml`)

```yaml
id: customerID
target: Churn                      # {No, Yes} -> y in {0, 1}
audit_only: [gender, SeniorCitizen]   # gender {Female, Male}; SeniorCitizen {0, 1}
numeric_raw:                       # ranges enforced by validation and by Pydantic
  tenure:         {min: 0, max: 72, integer: true}
  MonthlyCharges: {min_exclusive: 0, max: 150}
  TotalCharges:   {min: 0}
categorical:                       # order below = encoder order; values are exact strings
  Partner:          ["No", "Yes"]
  Dependents:       ["No", "Yes"]
  PhoneService:     ["No", "Yes"]
  MultipleLines:    ["No", "No phone service", "Yes"]
  InternetService:  ["DSL", "Fiber optic", "No"]
  OnlineSecurity:   ["No", "No internet service", "Yes"]
  OnlineBackup:     ["No", "No internet service", "Yes"]
  DeviceProtection: ["No", "No internet service", "Yes"]
  TechSupport:      ["No", "No internet service", "Yes"]
  StreamingTV:      ["No", "No internet service", "Yes"]
  StreamingMovies:  ["No", "No internet service", "Yes"]
  Contract:         ["Month-to-month", "One year", "Two year"]
  PaperlessBilling: ["No", "Yes"]
  PaymentMethod:    ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
```

- Raw file: 21 columns = `customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn`.
- `SERVICE_COLS` (9): `PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies`. A column counts when its value is not in `{"No", "No internet service", "No phone service"}` (so `DSL` and `Fiber optic` count). Real range is 1–9.
- `SUPPORT_COLS` (4): `OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport`; count of `== "Yes"`.
- Model input order: numeric `[tenure, MonthlyCharges, TotalCharges, total_services, support_services, charge_ratio]`, then the 14 categoricals in schema order. 6 + 39 = 45 columns; 20 explainable features.
- Expected file facts (validation asserts): 7,043 rows, 1,869 `Churn == "Yes"`, 11 blank `TotalCharges`, all with `tenure == 0`.

### 2.2 Protocol

1. Split: sort by `customerID`; `train_test_split(test_size=1057, stratify=y, random_state=42)`, then on the remainder `test_size=1056`, same seed. Result 4930 / 1056 / 1057.
2. Preprocessor: `ColumnTransformer([("num", Pipeline(SimpleImputer("median"), StandardScaler()), NUM), ("cat", Pipeline(SimpleImputer("most_frequent"), OneHotEncoder(categories=<schema lists>, handle_unknown="ignore", sparse_output=False, dtype=np.float32)), CAT)])`, fit on train only, output cast to float32.
3. Every model exposes one thing: `predict_logit` (raw log-odds). LR `decision_function`; XGBoost `predict(output_margin=True)`; MLP forward in `eval()`; Dummy `logit(prior)`.
4. XGBoost 2.x: `early_stopping_rounds=50` and `eval_metric="aucpr"` go in the constructor, not `fit`. `scale_pos_weight` and MLP `pos_weight` = `n_neg / n_pos` computed from `y_train`.
5. MLP: `torch.manual_seed(seed)`, seeded DataLoader generator, `torch.set_num_threads(1)`; restore best-validation-AP weights; save `state_dict` only (architecture in metadata).
6. Model selection on validation AP of raw logits (calibration is monotone, AP unchanged). Difference < 0.01 → simpler model, order LR < XGBoost < MLP.
7. Platt: `LogisticRegression(C=1e6)` on the 1-D validation logit → `a = coef`, `b = intercept`; assert `a > 0`. Do not use `CalibratedClassifierCV(cv="prefit")` (deprecated from sklearn 1.6, not usable for the MLP).
8. Threshold on calibrated validation scores, candidates from `precision_recall_curve`; positive iff `p >= threshold`; store the unrounded float. Then `threshold_high` (F4).
9. `lift@10%`: `k = ceil(0.10 * n)`, stable sort descending, `precision@k / prevalence`; `recall@10% = TP@k / n_pos`.
10. Test: one command, all five rows of the table at once, bootstrap 1,000 row resamples (seed 42, percentile 2.5/97.5) for AP, ROC-AUC, Brier, precision, recall, F1, lift@10%. Writes `reports/test_metrics.json` and refuses to run if the file exists.
11. Fairness: groups `gender` (Female vs Male) and `SeniorCitizen` (1 vs 0); gap = rate(first) − rate(second) for TPR and FPR at the global threshold; same bootstrap; output n, n_pos per group.

### 2.3 Signatures

```python
# src/churn/data.py
class DataValidationError(Exception): ...          # .failures: list[str], all failed checks, not just the first
def load_raw(path: Path) -> pd.DataFrame            # read_csv(dtype=str, keep_default_na=False)
def validate(df: pd.DataFrame, schema: dict) -> dict # raises DataValidationError; returns report dict
def clean(df: pd.DataFrame) -> pd.DataFrame         # numerics cast, blank TotalCharges -> 0.0, adds y (int8)
def write_manifest(csv_path: Path, df: pd.DataFrame, out: Path) -> dict  # sha256, n_rows, churn_rate, n_blank_total, n_dup_features
def make_split(df: pd.DataFrame, seed: int = 42, out: Path = Path("splits/split_v1.json")) -> dict[str, list[str]]
def load_split(df: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]

# src/churn/features.py
NUMERIC_RAW, ENGINEERED, CATEGORICAL, SERVICE_COLS, SUPPORT_COLS: list[str]; FEATURE_VERSION = 1
def add_features(df: pd.DataFrame) -> pd.DataFrame  # pure, stateless, returns a copy with 3 new columns
def build_preprocessor(schema: dict, engineered: bool = True) -> ColumnTransformer  # False -> 42 dims (ablation)
def feature_groups(pre: ColumnTransformer) -> list[str]  # len == input_dim; original feature name per output column

# src/churn/train.py
def train_dummy(X, y) -> DummyClassifier
def train_lr(X, y, cfg: dict) -> LogisticRegression
def train_xgb(X, y, X_val, y_val, cfg: dict) -> XGBClassifier          # early stop, then refit at best_iteration + 1
def train_mlp(X, y, X_val, y_val, cfg: dict, seed: int, pos_weight: float | None) -> tuple[torch.nn.Module, dict]
def predict_logit(model, X: np.ndarray) -> np.ndarray                  # shape (n,), float64
def main(argv: list[str] | None = None) -> int                         # --config --version [--experiments E00,E01,...]

# src/churn/evaluate.py
def fit_platt(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]
def apply_platt(logit: np.ndarray, a: float, b: float) -> np.ndarray
def ranking_metrics(y, score) -> dict        # ap, roc_auc, recall_at_10, lift_at_10
def threshold_metrics(y, p, t: float) -> dict # precision, recall, f1, tn, fp, fn, tp
def select_threshold(y, p, min_recall=0.70, min_precision=0.50) -> dict  # threshold, rule, t_lo, t_hi, precision, recall, f1
def bootstrap_ci(y, p, metric_fn, n_boot=1000, seed=42) -> tuple[float, float, float]  # point, lo, hi
def paired_bootstrap_delta(y, p_a, p_b, metric_fn, n_boot=1000, seed=42) -> tuple[float, float, float]
def fairness_gaps(y, p, group: pd.Series, t: float, n_boot=1000, seed=42) -> pd.DataFrame
def evaluate_test(bundle_dir: Path, df_test: pd.DataFrame, out: Path) -> dict  # raises if out exists

# src/churn/explain.py
def build_explainer(model_type: str, model, background: np.ndarray)    # "lr" | "xgboost" | "mlp"
def shap_logit(explainer, model_type: str, X: np.ndarray) -> tuple[np.ndarray, float]  # (n, input_dim) raw-logit SHAP, base
def aggregate(phi: np.ndarray, groups: list[str]) -> pd.DataFrame      # (n, 20)
def explain_one(bundle, row: dict, top_k: int = 5) -> dict             # base, logit, contributions[{feature, value, shap}], residual
def global_importance(bundle, df_val: pd.DataFrame, n: int = 500, seed: int = 42) -> pd.Series

# src/churn/bundle.py
@dataclass
class Bundle: preprocessor: ColumnTransformer; model: object; model_type: str; metadata: dict; background: np.ndarray
def save_bundle(out_dir: Path, preprocessor, model, model_type: str, metadata: dict, background: np.ndarray) -> Path
def load_bundle(model_dir: Path) -> Bundle                              # validates metadata keys, input_dim, golden rows
def predict_proba(bundle: Bundle, df: pd.DataFrame) -> np.ndarray       # 17 raw columns -> calibrated probability
```

Explainers: LR `shap.LinearExplainer(model, background)`; XGBoost `shap.TreeExplainer(model)` (path-dependent, raw margin, background unused); MLP `shap.GradientExplainer(model, torch.from_numpy(background))`.

`metadata.json` required keys: `model_type, version, feature_version, input_dim, feature_names (45), feature_groups (45), schema, calibration {method, a, b}, threshold, threshold_high, threshold_rule, mlp {hidden: [64, 32], dropout: 0.2} | null, metrics_val, golden, git_sha, mlflow_run_id, split_id, seed, created_at`.

### 2.4 Pinned versions (Python 3.11, data/modeling only)

```text
numpy==1.26.4        pandas==2.2.3       scipy==1.13.1       scikit-learn==1.5.2
xgboost==2.1.4       torch==2.5.1        shap==0.46.0        numba==0.60.0
llvmlite==0.43.0     mlflow==2.19.0      joblib==1.4.2       pyyaml==6.0.2      matplotlib==3.9.2
```

Chosen as a conservative, mutually compatible set (numpy 1.x keeps numba/shap simple; xgboost 2.1 avoids the 3.x model-format changes that broke older `TreeExplainer`). Not install-tested in this review: run `pip install -r requirements.txt` in a clean 3.11 venv on day 1. In Docker install torch from `https://download.pytorch.org/whl/cpu`; on macOS xgboost needs `brew install libomp`.

## 3. Acceptance criteria

**data.py**
- Real CSV passes; report shows 7,043 rows, 1,869 positives, 11 blank `TotalCharges` set to 0.0.
- Each of these raises `DataValidationError` naming the check: missing column, extra target value, duplicate `customerID`, `TotalCharges="abc"`, blank `TotalCharges` with `tenure=5`, unknown category, `tenure=73`, churn rate outside [0.20, 0.35].
- `make_split` twice gives byte-identical JSON; sets are disjoint, sizes 4930/1056/1057, churn rate within ±0.005 of 0.265 in each.

**features.py**
- Hand-made rows: all-"No" internet customer with phone only → `total_services == 1`; fibre + all add-ons + multiple lines → 9 and `support_services == 4`.
- `charge_ratio`: `tenure=0` → 1.0; `TotalCharges=0, tenure=5` → 1.0; values clipped to [0.5, 2.0]; never NaN/inf.
- `build_preprocessor` output is `(n, 45)` float32 on real data and on the 300-row fixture; `engineered=False` gives 42. `feature_groups` has 45 entries and 20 unique values.

**train.py**
- Same seed twice → identical validation logits (LR, XGBoost exact; MLP to 1e-6 on CPU).
- XGBoost refit matches the early-stopped model on validation to 1e-6.
- E00 validation AP within 0.01 of prevalence; every other model beats it. MLflow run has params, seed, split id, git SHA, validation metrics.
- E03 and E04 each log 3 runs plus mean ± std.

**evaluate.py**
- `fit_platt` returns `a > 0`; ranking metrics identical before and after calibration.
- `select_threshold` on a synthetic case returns a point with both constraints satisfied and `rule == "constrained_f1"`; on an infeasible case returns `rule == "max_f1"`.
- `threshold_high >= threshold`.
- `evaluate_test` second call raises. Output has point + CI for all seven metrics, for all five rows.
- `fairness_gaps` returns per-attribute TPR gap, FPR gap, CIs, group n and n_pos; verdict column is one of `flag`, `inconclusive`, `no gap`.

**explain.py**
- LR and XGBoost: `|base + sum(phi) − logit(churn_score)| < 1e-4` on 50 validation rows.
- MLP: two calls with the same input return identical values; residual reported, median < 0.1 logit.
- Aggregated output has exactly 20 features; top-5 list sorted by `|shap|`.

**bundle.py**
- `save_bundle` → `load_bundle` round trip reproduces validation scores to 1e-6.
- Load fails with a clear error when: a metadata key is missing, `input_dim` ≠ preprocessor width, `feature_version` ≠ code constant, a golden row deviates by > 1e-5.
- `predict_proba` on a 17-column frame returns values in [0, 1] and is deterministic; fixture bundle built from 300 synthetic rows (uniform over schema categories, label from a simple rule) loads through the same path in under 5 s.
