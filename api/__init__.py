"""FastAPI service for churn scoring."""

import churn  # noqa: F401  (loads xgboost before torch, see churn/__init__.py)
