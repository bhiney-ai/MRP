"""Load data/raw/<as_of>/*.csv into typed frames and join NetSuite to the Vendor Hub."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mrp.config import RAW_DIR

_NOTION_ID = re.compile(r"([0-9a-f]{32})")


def notion_id(url) -> str | None:
    if not isinstance(url, str):
        return None
    m = _NOTION_ID.search(url.replace("-", ""))
    return m.group(1) if m else None


def notion_ids(cell) -> list[str]:
    """A relation cell from Notion SQL is a JSON array of page URLs (or empty)."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or cell == "":
        return []
    try:
        vals = json.loads(cell) if isinstance(cell, str) else list(cell)
    except (json.JSONDecodeError, TypeError):
        vals = [cell]
    return [i for i in (notion_id(v) for v in vals) if i]


def multi_select(cell) -> list[str]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or cell == "":
        return []
    try:
        v = json.loads(cell)
        return [str(x) for x in v] if isinstance(v, list) else [str(v)]
    except (json.JSONDecodeError, TypeError):
        return [s.strip() for s in str(cell).split(",") if s.strip()]


def ns_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")


@dataclass
class Inputs:
    as_of: date
    demand: pd.DataFrame          # item_id, dc, m_YYYY_MM...
    month_cols: list[str]
    po_receipts: pd.DataFrame     # po_id, vendor_id, dc, po_date, first_rcpt_date, lt_days
    on_hand: pd.DataFrame         # item_id, dc, on_hand, committed
    open_po: pd.DataFrame         # po_id, tranid, vendor_id, po_date, item_id, dc, open_qty, expected_date
    item_vendor: pd.DataFrame     # item_id, dc, vendor_id, n_pos, qty, amount, last_po_date
    items: pd.DataFrame           # item_id, item_name, item_uuid, class_id, unit_cost, ...
    vendors_ns: pd.DataFrame
    classes: pd.DataFrame
    recent_pos: pd.DataFrame
    warehouses: pd.DataFrame      # code, timezone, status, notion_id
    hub_vendors: pd.DataFrame     # notion_id, vendor, ns_vendor_id, ...
    hub_lanes: pd.DataFrame       # vendor_id (NS), dc, order_days, cutoff, cadence, ...
    hub_items: pd.DataFrame       # item_uuid, vendor_id (NS), case_pack, moq, ...
    row_counts: dict = field(default_factory=dict)


def _read(raw: Path, name: str, required: bool = True) -> pd.DataFrame:
    p = raw / f"{name}.csv"
    if not p.exists() or p.stat().st_size <= 1:
        if required:
            raise FileNotFoundError(f"missing extract {p}; see docs/EXTRACT.md")
        return pd.DataFrame()
    return pd.read_csv(p, low_memory=False)


def load_inputs(as_of: date, raw_dir: Path | None = None) -> Inputs:
    raw = raw_dir or (RAW_DIR / as_of.isoformat())
    counts: dict[str, int] = {}

    # ---- demand (several month-chunk extracts, merged on item x DC)
    parts = []
    for p in sorted(raw.glob("demand_*.csv")):
        d = pd.read_csv(p)
        counts[p.stem] = len(d)
        d = d.dropna(subset=["dc"])
        parts.append(d.groupby(["item_id", "dc"], as_index=False).sum(numeric_only=True))
    if not parts:
        raise FileNotFoundError(f"no demand_*.csv in {raw}")
    demand = parts[0]
    for d in parts[1:]:
        demand = demand.merge(d, on=["item_id", "dc"], how="outer")
    month_cols = sorted(c for c in demand.columns if c.startswith("m_"))
    demand[month_cols] = demand[month_cols].fillna(0).clip(lower=0)
    demand["item_id"] = demand["item_id"].astype(int)

    # ---- lead-time history
    por = _read(raw, "po_receipts")
    counts["po_receipts"] = len(por)
    por = por.dropna(subset=["dc"]).copy()
    por["po_date"] = ns_date(por["po_date"])
    por["first_rcpt_date"] = ns_date(por["first_rcpt_date"])
    por["lt_days"] = (por["first_rcpt_date"] - por["po_date"]).dt.days

    oh = _read(raw, "on_hand")
    counts["on_hand"] = len(oh)
    oh = oh.dropna(subset=["dc"]).groupby(["item_id", "dc"], as_index=False)[["on_hand", "committed"]].sum()

    opo = _read(raw, "open_po_lines")
    counts["open_po_lines"] = len(opo)
    opo = opo.dropna(subset=["dc"]).copy()
    opo["po_date"] = ns_date(opo["po_date"])
    opo["expected_date"] = ns_date(opo["expected_date"])

    iv = _read(raw, "item_vendor_history")
    counts["item_vendor_history"] = len(iv)
    iv = iv.dropna(subset=["dc"]).copy()
    iv["last_po_date"] = ns_date(iv["last_po_date"])

    items = _read(raw, "items")
    counts["items"] = len(items)
    items["item_uuid"] = items["item_uuid"].astype(str).str.lower().str.strip()

    vendors_ns = _read(raw, "vendors_ns", required=False)
    classes = _read(raw, "classes", required=False)
    recent = _read(raw, "recent_pos", required=False)
    if not recent.empty:
        recent = recent.dropna(subset=["dc"]).copy()
        recent["po_date"] = ns_date(recent["po_date"])

    # ---- Vendor Hub
    wh = _read(raw, "warehouses")
    wh["notion_id"] = wh["url"].map(notion_id)
    wh_by_id = dict(zip(wh["notion_id"], wh["code"]))

    hv = _read(raw, "hub_vendors")
    counts["hub_vendors"] = len(hv)
    hv["notion_id"] = hv["url"].map(notion_id)
    hv["ns_vendor_id"] = pd.to_numeric(hv["ns_vendor_id"], errors="coerce")
    v_by_id = dict(zip(hv["notion_id"], hv["ns_vendor_id"]))

    hl = _read(raw, "hub_lanes")
    counts["hub_lanes"] = len(hl)
    hl["vendor_id"] = hl["vendor_ref"].map(lambda c: next((v_by_id.get(i) for i in notion_ids(c)), np.nan))
    hl["dc"] = hl["warehouse_ref"].map(lambda c: next((wh_by_id.get(i) for i in notion_ids(c)), None))
    hl["order_days"] = hl["order_days"].map(multi_select)
    hl = hl.dropna(subset=["vendor_id", "dc"])

    hi = _read(raw, "hub_items")
    counts["hub_items"] = len(hi)
    hi["item_uuid"] = hi["item_uuid"].astype(str).str.lower().str.strip()
    hi["vendor_id"] = hi["vendor_ref"].map(lambda c: next((v_by_id.get(i) for i in notion_ids(c)), np.nan))
    hi["dcs"] = hi["warehouse_refs"].map(lambda c: [wh_by_id[i] for i in notion_ids(c) if i in wh_by_id])

    return Inputs(
        as_of=as_of, demand=demand, month_cols=month_cols, po_receipts=por, on_hand=oh, open_po=opo,
        item_vendor=iv, items=items, vendors_ns=vendors_ns, classes=classes, recent_pos=recent,
        warehouses=wh, hub_vendors=hv, hub_lanes=hl, hub_items=hi, row_counts=counts,
    )
