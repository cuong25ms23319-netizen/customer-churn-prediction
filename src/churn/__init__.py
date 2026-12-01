"""Telco customer churn prediction: data, features, training, evaluation and bundles."""

# xgboost must load its OpenMP runtime before torch does: on macOS arm64 the reverse import
# order segfaults on the first XGBoost fit. Every churn module imports this package first.
import xgboost  # noqa: F401
