"""Turn a daily demand projection into dated, rounded, consolidated planned POs.

Date rules (all dates are calendar days in the DC's timezone):
  need_by            first day projected inventory would fall below safety stock
  lt_buffer_days     ceil(lt_mean + z x lt_sd)  (z = 1.65 -> ~95% of POs arrive by need_by)
  ECD                latest lane order day on or before (need_by - lt_buffer_days);
                     if that is already past, the next order day on or after as_of (flag expedite)
  delivery_date      ECD + round(lt_mean)                 expected arrival
  delivery_date_p95  ECD + lt_buffer_days                 95% arrival bound (<= need_by unless expedite)
  at_risk            delivery_date_p95 > need_by           even ordering today won't protect need_by
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from mrp.config import WEEKDAYS


# ------------------------------------------------------------------ date math

def _allowed(order_days: list[str] | None) -> set[int]:
    days = {WEEKDAYS.index(d) for d in (order_days or []) if d in WEEKDAYS}
    return days or {0, 1, 2, 3, 4}


def snap_back(d: date, order_days: list[str] | None) -> date:
    allowed = _allowed(order_days)
    for _ in range(7):
        if d.weekday() in allowed:
            return d
        d -= timedelta(days=1)
    return d


def snap_forward(d: date, order_days: list[str] | None) -> date:
    allowed = _allowed(order_days)
    for _ in range(7):
        if d.weekday() in allowed:
            return d
        d += timedelta(days=1)
    return d


def po_dates(need_by: date, as_of: date, lt_mean: float, buffer_days: int, order_days: list[str] | None) -> dict:
    raw_ecd = need_by - timedelta(days=buffer_days)
    ecd = snap_back(raw_ecd, order_days)
    expedite = ecd < as_of
    if expedite:
        ecd = snap_forward(as_of, order_days)
    delivery = ecd + timedelta(days=int(round(lt_mean)))
    p95 = ecd + timedelta(days=buffer_days)
    return {
        "ecd": ecd,
        "delivery_date": delivery,
        "delivery_date_p95": p95,
        "need_by_date": need_by,
        "expedite": expedite,
        "at_risk": p95 > need_by,
    }


# ------------------------------------------------------------------ quantities

def round_order_qty(qty: float, case_pack: float | None, moq_eaches: float | None) -> float:
    """Round up to whole cases, then up to the MOQ (itself rounded to whole cases)."""
    if qty <= 0:
        return 0.0
    cp = case_pack if case_pack and case_pack > 0 else 1.0
    q = math.ceil(qty / cp - 1e-9) * cp
    if moq_eaches and moq_eaches > 0:
        q = max(q, math.ceil(moq_eaches / cp - 1e-9) * cp)
    return float(q)


# ------------------------------------------------------------------ projection

def daily_demand(monthly_f: np.ndarray, as_of: date, n_days: int) -> np.ndarray:
    """Spread monthly forecasts (f[0] = as_of's month) evenly over each month's days."""
    out = np.zeros(n_days)
    for t in range(n_days):
        d = as_of + timedelta(days=t)
        k = (d.year - as_of.year) * 12 + d.month - as_of.month
        k = min(k, len(monthly_f) - 1)
        dim = (date(d.year + (d.month == 12), d.month % 12 + 1, 1) - date(d.year, d.month, 1)).days
        out[t] = monthly_f[k] / dim
    return out


def plan_item(
    as_of: date,
    d: np.ndarray,                 # daily demand, index 0 = as_of
    on_hand: float,
    receipts: dict[int, float],    # day index -> scheduled receipt qty (open POs)
    ss: float,
    cycle_days: int,
    case_pack: float | None,
    moq_eaches: float | None,
) -> tuple[list[dict], np.ndarray]:
    """Walk the projection; whenever end-of-day inventory would go below SS, plan a receipt on
    that day sized to bring inventory back to SS + one cycle of demand (order-up-to).
    Returns (planned lines, end-of-day projected inventory including planned receipts)."""
    proj = float(on_hand)
    lines = []
    n = len(d)
    traj = np.zeros(n)
    for t in range(n):
        proj += receipts.get(t, 0.0)
        proj -= d[t]
        if proj < ss - 1e-9:
            target = ss + d[t + 1: t + 1 + cycle_days].sum()
            qty = round_order_qty(target - proj, case_pack, moq_eaches)
            if qty > 0:
                lines.append({"need_by_day": t, "qty_each": qty, "proj_before": proj})
                proj += qty
        traj[t] = proj
    return lines, traj


# ------------------------------------------------------------------ consolidation

def consolidate(lines: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Group lines of one vendor x DC into POs: a PO opens at the earliest ECD and absorbs every
    line whose ECD is within `window_days`; absorbed lines move to the PO's (earlier) ECD.
    Requires columns vendor_id, dc, ecd, lt_mean, lt_buffer_days."""
    if lines.empty:
        lines["plan_po_id"] = []
        return lines
    lines = lines.sort_values(["vendor_id", "dc", "ecd", "item_id"]).copy()
    po_ecd = []
    cur_key, start = None, None
    for r in lines.itertuples(index=False):
        key = (r.vendor_id, r.dc)
        if key != cur_key or (r.ecd - start).days >= window_days:
            cur_key, start = key, r.ecd
        po_ecd.append(start)
    lines["ecd_original"] = lines["ecd"]
    lines["ecd"] = po_ecd
    moved = lines["ecd"] != lines["ecd_original"]
    lines.loc[moved, "delivery_date"] = lines.loc[moved].apply(
        lambda r: r.ecd + timedelta(days=int(round(r.lt_mean))), axis=1)
    lines.loc[moved, "delivery_date_p95"] = lines.loc[moved].apply(
        lambda r: r.ecd + timedelta(days=int(r.lt_buffer_days)), axis=1)
    lines["plan_po_id"] = (
        lines["vendor_id"].astype(int).astype(str) + "-" + lines["dc"] + "-" + pd.to_datetime(lines["ecd"]).dt.strftime("%Y%m%d")
    )
    return lines
