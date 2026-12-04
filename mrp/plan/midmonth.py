"""15th-of-month refresh: lock the first half, reconcile it against NetSuite, re-plan the rest.

baseline = the plan published on the 1st (data/plans/<YYYY-MM-01>/po_plan.csv)
new      = a fresh full plan computed as of the 15th (fresh on-hand, open POs, demand)

Locked lines (baseline ECD < as_of) are checked against POs actually created since the baseline:
  placed        a PO for that vendor x DC x item exists with qty within tolerance
  qty_variance  a PO exists but qty differs by more than the tolerance
  missed        no PO; the new plan re-raises the need (usually flagged expedite)

Open lines (baseline ECD >= as_of) are compared to the new plan, matched per vendor x DC x item in
ECD order:
  unchanged / qty_changed / date_changed / qty_and_date_changed / added / cancelled
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

KEY = ["vendor_id", "dc", "item_id"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("ecd", "delivery_date", "need_by_date"):
        if c in df:
            df[c] = pd.to_datetime(df[c]).dt.date
    df["vendor_id"] = df["vendor_id"].astype(int)
    df["item_id"] = df["item_id"].astype(int)
    return df


def reconcile_locked(baseline: pd.DataFrame, recent_pos: pd.DataFrame, as_of: date, tol: float) -> pd.DataFrame:
    b = _prep(baseline)
    locked = b[b["ecd"] < as_of].copy()
    if locked.empty:
        return locked.assign(status=[], actual_qty=[], actual_po=[])
    rp = recent_pos.copy()
    if rp.empty:
        rp = pd.DataFrame(columns=KEY + ["qty", "tranid"])
    rp["vendor_id"] = rp["vendor_id"].astype(int)
    rp["item_id"] = rp["item_id"].astype(int)
    act = rp.groupby(KEY, as_index=False).agg(actual_qty=("qty", "sum"), actual_po=("tranid", lambda s: ",".join(sorted(map(str, set(s))))))
    planned = locked.groupby(KEY, as_index=False).agg(planned_qty=("qty_each", "sum"))
    m = planned.merge(act, on=KEY, how="left")
    m["status"] = np.where(
        m["actual_qty"].isna(), "missed",
        np.where((m["actual_qty"] - m["planned_qty"]).abs() <= tol * m["planned_qty"], "placed", "qty_variance"),
    )
    return locked.merge(m[KEY + ["status", "actual_qty", "actual_po"]], on=KEY, how="left")


def diff_open(baseline: pd.DataFrame, new: pd.DataFrame, as_of: date, qty_tol: float, date_tol: int) -> pd.DataFrame:
    b = _prep(baseline)
    n = _prep(new)
    b = b[b["ecd"] >= as_of].sort_values(KEY + ["ecd"]).copy()
    n = n[n["ecd"] >= as_of].sort_values(KEY + ["ecd"]).copy()
    b["seq"] = b.groupby(KEY).cumcount()
    n["seq"] = n.groupby(KEY).cumcount()
    cols = ["plan_po_id", "ecd", "delivery_date", "need_by_date", "qty_each", "ext_cost"]
    m = b[KEY + ["seq"] + cols].merge(n[KEY + ["seq"] + cols], on=KEY + ["seq"], how="outer", suffixes=("_old", "_new"))
    def classify(r) -> str:
        if pd.isna(r["qty_each_old"]):
            return "added"
        if pd.isna(r["qty_each_new"]):
            return "cancelled"
        dq = abs(r["qty_each_new"] - r["qty_each_old"]) > qty_tol * max(r["qty_each_old"], 1)
        dd = abs((r["ecd_new"] - r["ecd_old"]).days) > date_tol
        return {(False, False): "unchanged", (True, False): "qty_changed", (False, True): "date_changed",
                (True, True): "qty_and_date_changed"}[(dq, dd)]
    m["change_type"] = m.apply(classify, axis=1)
    m["qty_delta"] = m["qty_each_new"].fillna(0) - m["qty_each_old"].fillna(0)
    m["ecd_shift_days"] = m.apply(
        lambda r: (r["ecd_new"] - r["ecd_old"]).days if pd.notna(r["ecd_new"]) and pd.notna(r["ecd_old"]) else np.nan, axis=1)
    # carry descriptive columns from whichever side exists
    desc = ["vendor", "item_name", "item_uuid", "vendor_item_code"]
    d = pd.concat([n[KEY + desc], b[KEY + desc]]).drop_duplicates(KEY)
    return m.merge(d, on=KEY, how="left").sort_values(["change_type", "vendor", "dc", "item_name"]).reset_index(drop=True)
