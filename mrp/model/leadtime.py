"""Lane parameters: lead time mean/sd, cadence, order days, cutoff, order minimum.

One row per vendor x DC lane. Every value carries a *_source column so curated (Hub) vs
inferred (NetSuite history) vs default values are visible in the plan and data-quality report.

Lead-time fallback order:
  lane      >= min_pos_for_lane received POs on this vendor x DC in NetSuite
  vendor    >= min_pos_for_lane received POs for the vendor across all DCs
  hub_lane  Vendor Lanes "Mean lead time (days)"; sd = default_cv x mean
  hub_vendor Vendors "Mean lead time (days)"; sd = default_cv x mean
  default   default_mean_days; sd = default_cv x mean
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mrp.config import WEEKDAYS


def _stats(g: pd.DataFrame) -> pd.Series:
    x = g["lt_days"].to_numpy(float)
    return pd.Series({
        "lt_n": len(x),
        "lt_mean": x.mean() if len(x) else np.nan,
        "lt_sd": x.std(ddof=1) if len(x) > 1 else np.nan,
        "lt_p95": np.percentile(x, 95) if len(x) else np.nan,
    })


def lead_time_table(po_receipts: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (lane_stats, vendor_stats) from valid received POs."""
    lt = cfg["lead_time"]
    valid = po_receipts[(po_receipts["lt_days"] >= 0) & (po_receipts["lt_days"] <= lt["max_valid_days"])]
    lane = valid.groupby(["vendor_id", "dc"]).apply(_stats, include_groups=False).reset_index()
    vend = valid.groupby("vendor_id").apply(_stats, include_groups=False).reset_index()
    return lane, vend


def infer_cadence_days(po_dates: pd.Series, buckets: dict[str, int]) -> tuple[int | None, int]:
    """Median gap between distinct PO dates, snapped to weekly/biweekly/monthly."""
    d = pd.Series(sorted(pd.to_datetime(po_dates).dt.normalize().unique()))
    if len(d) < 3:
        return None, len(d)
    gap = float(np.median(np.diff(d.values).astype("timedelta64[D]").astype(int)))
    if gap <= 10:
        return buckets["Weekly"], len(d)
    if gap <= 21:
        return buckets["Biweekly"], len(d)
    return buckets["Monthly"], len(d)


def infer_order_days(po_dates: pd.Series, min_share: float) -> list[str]:
    wd = pd.to_datetime(po_dates).dt.dayofweek
    if len(wd) < 5:
        return []
    share = wd.value_counts(normalize=True)
    return [WEEKDAYS[i] for i in sorted(share[share >= min_share].index) if i < 5] or []


def build_lanes(
    lanes_needed: pd.DataFrame,   # vendor_id, dc (the lanes the plan will use)
    po_receipts: pd.DataFrame,
    hub_lanes: pd.DataFrame,
    hub_vendors: pd.DataFrame,
    warehouses: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    lt_cfg, o_cfg = cfg["lead_time"], cfg["ordering"]
    z = lt_cfg["z"]
    lane_stats, vend_stats = lead_time_table(po_receipts, cfg)
    min_n = lt_cfg["min_pos_for_lane"]

    df = lanes_needed[["vendor_id", "dc"]].drop_duplicates().copy()
    df = df.merge(lane_stats, on=["vendor_id", "dc"], how="left")
    df = df.merge(vend_stats.add_prefix("v_").rename(columns={"v_vendor_id": "vendor_id"}), on="vendor_id", how="left")

    hl = hub_lanes.drop_duplicates(["vendor_id", "dc"]).set_index(["vendor_id", "dc"])
    hv = hub_vendors.dropna(subset=["ns_vendor_id"]).drop_duplicates("ns_vendor_id").set_index("ns_vendor_id")
    tz = dict(zip(warehouses["code"], warehouses["timezone"]))
    dc_status = dict(zip(warehouses["code"], warehouses["status"]))

    rows = []
    for r in df.itertuples(index=False):
        key = (r.vendor_id, r.dc)
        hub = hl.loc[key] if key in hl.index else None
        hvr = hv.loc[r.vendor_id] if r.vendor_id in hv.index else None

        # --- lead time
        if pd.notna(r.lt_n) and r.lt_n >= min_n:
            mean, sd, n, src = r.lt_mean, r.lt_sd, int(r.lt_n), "lane"
        elif pd.notna(r.v_lt_n) and r.v_lt_n >= min_n:
            mean, sd, n, src = r.v_lt_mean, r.v_lt_sd, int(r.v_lt_n), "vendor"
        elif hub is not None and pd.notna(hub.get("hub_lt_mean")):
            mean, sd, n, src = float(hub["hub_lt_mean"]), np.nan, 0, "hub_lane"
        elif hvr is not None and pd.notna(hvr.get("hub_lt_mean")):
            mean, sd, n, src = float(hvr["hub_lt_mean"]), np.nan, 0, "hub_vendor"
        else:
            mean, sd, n, src = float(lt_cfg["default_mean_days"]), np.nan, 0, "default"
        if pd.isna(sd):
            sd = lt_cfg["default_cv"] * mean
        sd = max(float(sd), 0.5)  # never pretend a lead time is perfectly certain
        buffer_days = int(np.ceil(mean + z * sd))

        # --- cadence / review cycle
        lane_pos = po_receipts[(po_receipts["vendor_id"] == r.vendor_id) & (po_receipts["dc"] == r.dc)]["po_date"]
        cad_hub = hub.get("cadence") if hub is not None else None
        if isinstance(cad_hub, str) and cad_hub in o_cfg["cadence_buckets"]:
            cadence, cad_src = o_cfg["cadence_buckets"][cad_hub], "hub"
        else:
            inferred, _ = infer_cadence_days(lane_pos, o_cfg["cadence_buckets"])
            cadence, cad_src = (inferred, "inferred") if inferred else (o_cfg["default_cadence_days"], "default")
        rc_hub = hub.get("review_cycle_days") if hub is not None else None
        review = int(rc_hub) if rc_hub is not None and pd.notna(rc_hub) and rc_hub > 0 else cadence

        # --- order days
        od_hub = list(hub.get("order_days") or []) if hub is not None else []
        if od_hub:
            order_days, od_src = od_hub, "hub"
        else:
            inferred_days = infer_order_days(lane_pos, o_cfg["order_day_min_share"])
            order_days, od_src = (inferred_days, "inferred") if inferred_days else (list(o_cfg["default_order_days"]), "default")

        cutoff = hub.get("cutoff") if hub is not None else None
        omin = hub.get("order_minimum") if hub is not None else None
        omin_unit = hub.get("order_min_unit") if hub is not None else None

        rows.append({
            "vendor_id": r.vendor_id, "dc": r.dc,
            "lt_mean": round(float(mean), 2), "lt_sd": round(float(sd), 2), "lt_n": n, "lt_source": src,
            "lt_buffer_days": buffer_days,
            "cadence_days": int(cadence), "cadence_source": cad_src, "review_cycle_days": int(review),
            "order_days": order_days, "order_days_source": od_src,
            "cutoff": cutoff if isinstance(cutoff, str) and cutoff.strip() else None,
            "timezone": tz.get(r.dc),
            "dc_status": dc_status.get(r.dc),
            "order_minimum": float(omin) if omin is not None and pd.notna(omin) else None,
            "order_min_unit": omin_unit if isinstance(omin_unit, str) else None,
            "in_hub": hub is not None,
        })
    return pd.DataFrame(rows)
