"""Rolling-origin backtest on held-out days: accuracy, interval calibration, rain skill vs baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

from .data import RAIN_THRESHOLD_MM, VARIABLE_NAMES, VARIABLES
from .model import HORIZON, QUANTILES, build_input, exceedance_probability, predict_quantiles


def backtest(
    pipeline: Chronos2Pipeline, hourly: pd.DataFrame, timezone: str, holdout_days: int
) -> pd.DataFrame:
    """Forecast 24h from each midnight-UTC origin in the holdout and score against what actually happened."""
    n = len(hourly)
    origins = [n - d * HORIZON for d in range(holdout_days, 0, -1) if n - d * HORIZON >= 48]
    if not origins:
        raise SystemExit("holdout exceeds available history")

    tasks = [build_input(hourly.iloc[: o + HORIZON], timezone) for o in origins]
    preds = predict_all(pipeline, tasks)  # (origins, vars, quantiles, H)

    values = hourly[VARIABLE_NAMES].to_numpy().T
    truth = np.stack([values[:, o : o + HORIZON] for o in origins])
    # Persistence repeats the last hour; seasonal naive repeats the same hour of the previous day.
    persist = np.stack([np.repeat(values[:, o - 1 : o], HORIZON, axis=1) for o in origins])
    seasonal = np.stack([values[:, o - HORIZON : o] for o in origins])

    lo_i, med_i, hi_i = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)
    rows = []
    for j, var in enumerate(VARIABLES):
        y = truth[:, j]
        ok = ~np.isnan(y)
        median, lo, hi = preds[:, j, med_i], preds[:, j, lo_i], preds[:, j, hi_i]
        row = {
            "variable": var.name,
            "mae": np.abs(median - y)[ok].mean(),
            "mae_persistence": np.abs(persist[:, j] - y)[ok].mean(),
            "mae_seasonal": np.abs(seasonal[:, j] - y)[ok].mean(),
            # Nominal 80% interval; coverage far from 0.80 means the confidence is miscalibrated.
            "coverage80": ((y >= lo) & (y <= hi))[ok].mean(),
            "width80": (hi - lo)[ok].mean(),
        }
        if var.name == "rain_mm":
            prob = np.stack(
                [exceedance_probability(preds[i, j], RAIN_THRESHOLD_MM) for i in range(len(origins))]
            )
            occurred = (y > RAIN_THRESHOLD_MM).astype(float)
            base_rate = occurred[ok].mean()
            row["rain_rate"] = base_rate
            row["brier"] = ((prob - occurred) ** 2)[ok].mean()
            row["brier_climatology"] = ((base_rate - occurred) ** 2)[ok].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("variable")


def predict_all(pipeline: Chronos2Pipeline, tasks: list[dict]) -> np.ndarray:
    per_task = predict_quantiles(pipeline, tasks)
    return np.stack([np.stack([q[name] for name in VARIABLE_NAMES]) for q in per_task])
