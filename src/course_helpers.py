"""Regression evaluation helpers reused from the UT Austin ML and AI course material.

These two functions are NOT my own work — they are utility functions provided as part
of the course's "AI&ML Project" coursework and are reused here for the analysis in
the accompanying notebook. They are isolated in this module so the original code in
the notebook is clearly mine. Function bodies are reproduced from the course material
(with one-line docstring cleanup but otherwise behavior-identical) to preserve their
behavior in the analysis.

Functions
---------
- adj_r2_score
- model_performance_regression
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


def adj_r2_score(predictors, targets, predictions):
    """Compute adjusted R² to penalise model complexity (n samples, k features)."""
    r2 = r2_score(targets, predictions)
    n = predictors.shape[0]
    k = predictors.shape[1]
    return 1 - ((1 - r2) * (n - 1) / (n - k - 1))


def model_performance_regression(model, predictors, target):
    """Return RMSE, MAE, R², Adjusted R², and MAPE as a 1-row DataFrame."""
    pred = model.predict(predictors)

    r2 = r2_score(target, pred)
    adjr2 = adj_r2_score(predictors, target, pred)
    rmse = np.sqrt(mean_squared_error(target, pred))
    mae = mean_absolute_error(target, pred)
    mape = mean_absolute_percentage_error(target, pred)

    return pd.DataFrame(
        {
            "RMSE": rmse,
            "MAE": mae,
            "R-squared": r2,
            "Adj. R-squared": adjr2,
            "MAPE": mape,
        },
        index=[0],
    )
