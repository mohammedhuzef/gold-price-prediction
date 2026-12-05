"""Robust forecasting model used by the gold-price application."""

from __future__ import annotations

import numpy as np
import pandas as pd


class RatioLinearRegressor:
    """Ridge-regularized linear regressor for predicting next-day price ratio from momentum lags."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.feature_names_in_: list[str] = []
        self.intercept_: float = 1.0
        self.coef_: np.ndarray = np.array([])
        self.mean_ratio_: float = 1.0

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RatioLinearRegressor":
        self.feature_names_in_ = list(features.columns)
        x_values = features.to_numpy(dtype=float)
        target_values = target.to_numpy(dtype=float)
        self.mean_ratio_ = float(np.mean(target_values))

        # Design matrix with intercept column
        design_matrix = np.column_stack([np.ones(len(x_values)), x_values])
        n_features = design_matrix.shape[1]

        # Ridge regularized least-squares: (X^T X + alpha * I_reg)^(-1) X^T y
        reg_matrix = np.eye(n_features)
        reg_matrix[0, 0] = 0.0  # Do not regularize intercept

        lhs = design_matrix.T @ design_matrix + self.alpha * reg_matrix
        rhs = design_matrix.T @ target_values
        parameters = np.linalg.solve(lhs, rhs)

        self.intercept_ = float(parameters[0])
        self.coef_ = parameters[1:]
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        missing_features = set(self.feature_names_in_) - set(features.columns)
        if missing_features:
            raise ValueError(f"Missing model features: {', '.join(sorted(missing_features))}")
        x_values = features[self.feature_names_in_].to_numpy(dtype=float)
        return self.intercept_ + x_values @ self.coef_

    def __repr__(self) -> str:
        return f"RatioLinearRegressor(alpha={self.alpha}, intercept={self.intercept_:.6f})"


# Backward-compatibility alias
MeanRatioForecaster = RatioLinearRegressor
