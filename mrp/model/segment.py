"""ABC (forecast $ at cost) x XYZ (CV of monthly demand) per item x DC, and safety stock."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.44


def abc_xyz(fc: pd.DataFrame, unit_cost: pd.Series, cfg: dict) -> pd.DataFrame:
    seg = cfg["segmentation"]
    fcols = [c for c in fc.columns if c.startswith("f_")][:12]
    annual = fc[fcols].sum(axis=1) * unit_cost.fillna(0).to_numpy()
    order = np.argsort(-annual.to_numpy())
    share = np.zeros(len(fc))
    tot = annual.sum()
    if tot > 0:
        share[order] = np.cumsum(annual.to_numpy()[order]) / tot
    a_cut, b_cut = seg["abc_cuts"]
    abc = np.where(share <= a_cut, "A", np.where(share <= b_cut, "B", "C"))
    abc[annual.to_numpy() <= 0] = "C"
    x_cut, y_cut = seg["xyz_cuts"]
    cv = fc["hist_cv_12m"].to_numpy()
    xyz = np.where(np.isnan(cv) | (cv > y_cut), "Z", np.where(cv > x_cut, "Y", "X"))
    out = fc[["item_id", "dc"]].copy()
    out["annual_forecast_cost"] = annual.round(2)
    out["abc"] = abc
    out["xyz"] = xyz
    out["segment"] = out["abc"] + out["xyz"]
    return out


def safety_stock(sigma_month: float, lt_mean_days: float, review_days: float, service_level: float) -> float:
    """Demand-variability safety stock over the protection interval (lead time + review period).

    SS = z(service_level) x sigma_daily x sqrt(LT + R). Lead-time variability is deliberately
    left out: it is already covered by ordering at ECD = need_by - (mean + z_LT x sd).
    """
    if sigma_month <= 0:
        return 0.0
    z = NormalDist().inv_cdf(service_level)
    sigma_daily = sigma_month / np.sqrt(DAYS_PER_MONTH)
    return float(z * sigma_daily * np.sqrt(max(lt_mean_days + review_days, 1.0)))
