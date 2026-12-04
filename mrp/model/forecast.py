"""Monthly demand forecast per item x DC.

Method is chosen per series (see README "Forecast"):
  inactive     no demand in the last 12 months -> 0
  new_item     fewer than `new_item_max_months` months since first demand -> average of active months
  croston_sba  > `intermittent_zero_share` zero months in the active window -> Syntetos-Boylan
  seasonal     >= 24 active months and year-over-year profile correlation >= 0.7 ->
               multiplicative seasonal indices + SES on the de-seasonalized level (Holt-Winters style)
  ses          everything else

sigma_month is the standard deviation of one-step-ahead errors (or of the active history when
there are too few points); it feeds safety stock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ses(y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    level = y[0]
    errs = []
    for v in y[1:]:
        errs.append(v - level)
        level = alpha * v + (1 - alpha) * level
    return level, np.asarray(errs)


def _croston_sba(y: np.ndarray, alpha: float) -> float:
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    z = y[nz[0]]
    p = float(nz[0] + 1)
    last = nz[0]
    for i in nz[1:]:
        z = alpha * y[i] + (1 - alpha) * z
        p = alpha * (i - last) + (1 - alpha) * p
        last = i
    return (1 - alpha / 2) * z / p


def forecast_series(y: np.ndarray, first_month: int, cfg: dict, horizon: int) -> dict:
    """y: monthly history (oldest first). first_month: calendar month (1-12) of y[0].
    Returns dict(method, f (horizon array, starting the month after y ends), sigma, n_active)."""
    fc = cfg["forecast"]
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0 or y[-12:].sum() == 0:
        return {"method": "inactive", "f": np.zeros(horizon), "sigma": 0.0, "n_active": 0}
    act = y[nz[0]:]
    n = len(act)
    if n < fc["new_item_max_months"]:
        m = act.mean()
        return {"method": "new_item", "f": np.full(horizon, m), "sigma": 0.5 * m, "n_active": n}

    zero_share = float((act == 0).mean())
    if zero_share > fc["intermittent_zero_share"]:
        f = _croston_sba(act, fc["croston_alpha"])
        return {"method": "croston_sba", "f": np.full(horizon, f), "sigma": float(act.std(ddof=1)), "n_active": n}

    alpha = fc["ses_alpha"]
    if n >= fc["holt_winters_min_months"] and n >= 24:
        last24 = act[-24:]
        y1, y2 = last24[:12], last24[12:]
        if y1.std() > 0 and y2.std() > 0 and np.corrcoef(y1, y2)[0, 1] >= 0.7:
            # calendar month of each of the last 24 points
            start_cal = (first_month - 1 + len(y) - 24) % 12
            cal = (start_cal + np.arange(24)) % 12
            idx = np.ones(12)
            for k in range(12):
                vals = last24[cal == k] / (last24.mean() or 1)
                idx[k] = vals.mean() if len(vals) else 1.0
            idx = np.clip(idx / idx.mean(), 0.2, 5.0)
            deseason = last24 / idx[cal]
            level, errs = _ses(deseason, alpha)
            next_cal = (cal[-1] + 1 + np.arange(horizon)) % 12
            f = level * idx[next_cal]
            sigma = float(np.std(errs[-12:] * idx[cal[1:]][-12:], ddof=1)) if len(errs) > 2 else float(act.std())
            return {"method": "seasonal", "f": f, "sigma": sigma, "n_active": n}

    level, errs = _ses(act, alpha)
    sigma = float(np.std(errs[-12:], ddof=1)) if len(errs) > 2 else float(act.std())
    return {"method": "ses", "f": np.full(horizon, level), "sigma": sigma, "n_active": n}


def forecast_all(demand: pd.DataFrame, month_cols: list[str], cfg: dict, horizon: int) -> pd.DataFrame:
    """Returns one row per item x DC: method, sigma_month, n_active, f_0..f_{horizon-1}
    where f_0 is the month right after the last history month (= the as_of month)."""
    first_month = int(month_cols[0].split("_")[2])
    Y = demand[month_cols].to_numpy(float)
    out_rows, F = [], np.zeros((len(Y), horizon))
    for i, y in enumerate(Y):
        r = forecast_series(y, first_month, cfg, horizon)
        F[i] = np.maximum(r["f"], 0)
        out_rows.append((r["method"], max(r["sigma"], 0.0), r["n_active"]))
    res = demand[["item_id", "dc"]].copy()
    res["forecast_method"] = [r[0] for r in out_rows]
    res["sigma_month"] = [r[1] for r in out_rows]
    res["n_active_months"] = [r[2] for r in out_rows]
    res["hist_12m"] = Y[:, -12:].sum(axis=1)
    res["hist_cv_12m"] = np.where(
        Y[:, -12:].mean(axis=1) > 0, Y[:, -12:].std(axis=1, ddof=1) / np.maximum(Y[:, -12:].mean(axis=1), 1e-9), np.nan
    )
    fcols = [f"f_{k}" for k in range(horizon)]
    res[fcols] = F
    return res
