import numpy as np
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def compute_metrics(y_true_log, y_pred_log) -> dict[str, float]:
    """Compute regression metrics in dollars from log-scale values."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)

    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def mae_in_dollars(y_true_log, y_pred_log) -> float:
    """Return the MAE in dollars for log-scale prices."""
    return compute_metrics(y_true_log, y_pred_log)["mae"]


mae_scorer = make_scorer(mae_in_dollars, greater_is_better=False)