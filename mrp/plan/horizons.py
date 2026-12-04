"""Stage 1 (30-day POs), stage 2 (3-month rolling), stage 3 (13-month outlook)."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from mrp.extract.dates import add_months, month_start


def month_keys(as_of: date, n: int) -> list[str]:
    return [add_months(month_start(as_of), k).strftime("%Y-%m") for k in range(n)]


def stage1(lines: pd.DataFrame, as_of: date, days: int) -> pd.DataFrame:
    end = as_of + timedelta(days=days)
    s1 = lines[pd.to_datetime(lines["ecd"]) <= pd.Timestamp(end)].copy()
    return s1.sort_values(["ecd", "vendor", "dc", "plan_po_id", "item_name"]).reset_index(drop=True)


def stage2(
    lines: pd.DataFrame, monthly: pd.DataFrame, as_of: date, n_months: int,
) -> pd.DataFrame:
    """One row per vendor x DC x item x month for the next n_months (month 1 = as_of's month).
    monthly: item_id, dc, month, forecast_qty, projected_eom_on_hand (from the projection)."""
    months = month_keys(as_of, n_months)
    l = lines.copy()
    l["month"] = pd.to_datetime(l["ecd"]).dt.strftime("%Y-%m")
    l["receipt_month"] = pd.to_datetime(l["need_by_date"]).dt.strftime("%Y-%m")
    orders = (l[l["month"].isin(months)]
              .groupby(["item_id", "dc", "month"], as_index=False)
              .agg(planned_order_qty=("qty_each", "sum"), planned_order_cost=("ext_cost", "sum"),
                   po_count=("plan_po_id", "nunique"), first_ecd=("ecd", "min")))
    rec = (l[l["receipt_month"].isin(months)]
           .groupby(["item_id", "dc", "receipt_month"], as_index=False)
           .agg(planned_receipt_qty=("qty_each", "sum"))
           .rename(columns={"receipt_month": "month"}))
    m = monthly[monthly["month"].isin(months)].copy()
    out = (m.merge(orders, on=["item_id", "dc", "month"], how="left")
            .merge(rec, on=["item_id", "dc", "month"], how="left"))
    for c in ("planned_order_qty", "planned_order_cost", "po_count", "planned_receipt_qty"):
        out[c] = out[c].fillna(0)
    out["month_index"] = out["month"].map({k: i + 1 for i, k in enumerate(months)})
    # keep rows with any activity
    act = (out["forecast_qty"] > 0) | (out["planned_order_qty"] > 0)
    return out[act].sort_values(["month", "vendor", "dc", "item_name"]).reset_index(drop=True)


def stage3(lines: pd.DataFrame, monthly: pd.DataFrame, as_of: date, n_months: int) -> pd.DataFrame:
    """One row per vendor x DC x category x month for the next n_months: demand and buy, qty and $."""
    months = month_keys(as_of, n_months)
    l = lines.copy()
    l["month"] = pd.to_datetime(l["ecd"]).dt.strftime("%Y-%m")
    keys = ["vendor_id", "vendor", "dc", "category", "month"]
    buys = (l[l["month"].isin(months)].groupby(keys, as_index=False)
            .agg(planned_order_qty=("qty_each", "sum"), planned_order_cost=("ext_cost", "sum"),
                 po_count=("plan_po_id", "nunique"), sku_count=("item_id", "nunique")))
    m = monthly[monthly["month"].isin(months)].copy()
    m["forecast_cost"] = m["forecast_qty"] * m["unit_cost"].fillna(0)
    dem = m.groupby(keys, as_index=False).agg(forecast_qty=("forecast_qty", "sum"), forecast_cost=("forecast_cost", "sum"))
    out = dem.merge(buys, on=keys, how="outer")
    for c in ("planned_order_qty", "planned_order_cost", "po_count", "sku_count", "forecast_qty", "forecast_cost"):
        out[c] = out[c].fillna(0)
    out["month_index"] = out["month"].map({k: i + 1 for i, k in enumerate(months)})
    for c in ("forecast_cost", "planned_order_cost"):
        out[c] = out[c].round(2)
    return out.sort_values(["month", "vendor", "dc", "category"]).reset_index(drop=True)
