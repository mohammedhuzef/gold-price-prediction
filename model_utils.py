"""Robust hybrid forecasting model used by the Indian gold-price application."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


class RatioLinearRegressor:
    """Hybrid Standardized Ridge + shallow Gradient Boosting regressor for price ratios.

    Standardizes momentum lag features to unit variance during Ridge fitting,
    unfolds scaling back into exact closed-form ``intercept_`` and ``coef_``,
    and optionally blends with a regularized depth-2 GradientBoostingRegressor
    (``gbr_weight``) to capture nonlinear trend/mean-reversion regimes.
    """

    def __init__(
        self,
        alpha: float = 500.0,
        standardize: bool = True,
        gbr_weight: float = 0.70,
    ):
        self.alpha = float(alpha)
        self.standardize = standardize
        self.gbr_weight = float(np.clip(gbr_weight, 0.0, 1.0))
        self.feature_names_in_: list[str] = []
        self.feature_means_: np.ndarray = np.array([])
        self.feature_stds_: np.ndarray = np.array([])
        self.intercept_: float = 1.0
        self.coef_: np.ndarray = np.array([])
        self.mean_ratio_: float = 1.0
        self.gbr_: GradientBoostingRegressor | None = None

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RatioLinearRegressor":
        self.feature_names_in_ = list(features.columns)
        x_raw = features.to_numpy(dtype=float)
        y = target.to_numpy(dtype=float)
        self.mean_ratio_ = float(np.mean(y))

        if self.standardize:
            means = np.mean(x_raw, axis=0)
            stds = np.std(x_raw, axis=0)
            stds = np.where(stds < 1e-12, 1.0, stds)
            x_work = (x_raw - means) / stds
        else:
            means = np.zeros(x_raw.shape[1], dtype=float)
            stds = np.ones(x_raw.shape[1], dtype=float)
            x_work = x_raw

        self.feature_means_ = means
        self.feature_stds_ = stds

        # Design matrix with unregularized intercept column
        design_matrix = np.column_stack([np.ones(len(x_work)), x_work])
        n_cols = design_matrix.shape[1]
        reg_matrix = np.eye(n_cols)
        reg_matrix[0, 0] = 0.0

        lhs = design_matrix.T @ design_matrix + self.alpha * reg_matrix
        rhs = design_matrix.T @ y
        params = np.linalg.solve(lhs, rhs)

        z_intercept = float(params[0])
        z_coef = params[1:]

        raw_coef = z_coef / stds
        raw_intercept = z_intercept - float(np.sum(raw_coef * means))

        self.intercept_ = float(raw_intercept)
        self.coef_ = raw_coef

        if self.gbr_weight > 0.0:
            self.gbr_ = GradientBoostingRegressor(
                n_estimators=30,
                max_depth=2,
                learning_rate=0.04,
                min_samples_leaf=25,
                random_state=42,
            ).fit(x_raw, y)
        else:
            self.gbr_ = None

        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        missing_features = set(self.feature_names_in_) - set(features.columns)
        if missing_features:
            raise ValueError(f"Missing model features: {', '.join(sorted(missing_features))}")
        x_values = features[self.feature_names_in_].to_numpy(dtype=float)
        linear_pred = self.intercept_ + x_values @ self.coef_
        if self.gbr_ is not None and self.gbr_weight > 0.0:
            gbr_pred = self.gbr_.predict(x_values)
            return (1.0 - self.gbr_weight) * linear_pred + self.gbr_weight * gbr_pred
        return linear_pred

    def __repr__(self) -> str:
        return (
            f"RatioLinearRegressor(alpha={self.alpha}, gbr_weight={self.gbr_weight}, "
            f"standardize={self.standardize}, intercept={self.intercept_:.6f})"
        )


# Backward-compatibility alias
MeanRatioForecaster = RatioLinearRegressor
