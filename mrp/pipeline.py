"""End-to-end run: raw extracts -> buy plan tables in data/plans/<as_of>/."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from mrp.config import PLANS_DIR, load_config
from mrp.extract.dates import add_months, month_start
from mrp.inputs import Inputs, load_inputs
from mrp.model.forecast import forecast_all
from mrp.model.leadtime import build_lanes
from mrp.model.segment import abc_xyz, safety_stock
from mrp.plan import horizons, midmonth
from mrp.plan.po_builder import consolidate, daily_demand, plan_item, po_dates
from mrp.publish.writer import write_plan

EXTRA_SIM_DAYS = 150  # simulate past the horizon so needs just beyond it still get an ECD inside it


# ------------------------------------------------------------------ universe

def choose_vendor(inp: Inputs, keys: pd.DataFrame) -> pd.DataFrame:
    """Vendor per item x DC: the vendor with the most PO $ for it in the last 12 months
    (NetSuite); otherwise the Hub Vendor Items row for that item (if it covers the DC or is the
    only vendor). Returns item_id, dc, vendor_id, vendor_source."""
    iv = inp.item_vendor.sort_values(["amount", "last_po_date"], ascending=False)
    ns = iv.drop_duplicates(["item_id", "dc"])[["item_id", "dc", "vendor_id"]].assign(vendor_source="netsuite")
    out = keys.merge(ns, on=["item_id", "dc"], how="left")

    miss = out["vendor_id"].isna()
    if miss.any():
        uuid = dict(zip(inp.items["item_id"], inp.items["item_uuid"]))
        hub = inp.hub_items.dropna(subset=["vendor_id"])
        by_uuid = {u: g for u, g in hub.groupby("item_uuid")}
        picks = []
        for r in out[miss].itertuples():
            g = by_uuid.get(uuid.get(r.item_id))
            v = np.nan
            if g is not None:
                cov = g[g["dcs"].map(lambda ds: r.dc in ds)]
                if len(cov) >= 1:
                    v = cov["vendor_id"].iloc[0]
                elif g["vendor_id"].nunique() == 1:
                    v = g["vendor_id"].iloc[0]
            picks.append(v)
        out.loc[miss, "vendor_id"] = picks
        out.loc[miss & out["vendor_id"].notna(), "vendor_source"] = "hub"
    return out


def item_params(inp: Inputs, df: pd.DataFrame) -> pd.DataFrame:
    """Attach item master + Hub vendor-item parameters (case pack, MOQ, vendor code, price)."""
    it = inp.items[["item_id", "item_name", "item_uuid", "class_id", "unit_cost", "shelf_life_days",
                    "purchase_unit_eaches"]]
    df = df.merge(it, on="item_id", how="left")
    hub = (inp.hub_items.dropna(subset=["vendor_id"])
           .drop_duplicates(["item_uuid", "vendor_id"])
           [["item_uuid", "vendor_id", "vendor_item_code", "case_pack", "moq", "moq_unit", "purchase_price"]])
    df = df.merge(hub, on=["item_uuid", "vendor_id"], how="left")

    cp_hub = pd.to_numeric(df["case_pack"], errors="coerce")
    cp_ns = pd.to_numeric(df["purchase_unit_eaches"], errors="coerce")
    df["case_pack"] = cp_hub.where(cp_hub > 0, cp_ns.where(cp_ns > 0, 1.0))
    df["case_pack_source"] = np.where(cp_hub > 0, "hub", np.where(cp_ns > 0, "netsuite_purchase_unit", "default_1"))

    moq = pd.to_numeric(df["moq"], errors="coerce")
    unit = df["moq_unit"].fillna("Each")
    moq_e = np.where(unit == "Case", moq * df["case_pack"], np.where(unit == "Each", moq, np.nan))
    df["moq_eaches"] = np.where(moq > 0, moq_e, df["case_pack"])
    df["moq_source"] = np.where(moq > 0, np.where(unit == "Pallet", "hub_pallet_unconverted", "hub"), "inferred_case_pack")

    ns_cost = pd.to_numeric(df["unit_cost"], errors="coerce")
    hub_price = pd.to_numeric(df["purchase_price"], errors="coerce")
    df["unit_cost"] = ns_cost.where(ns_cost > 0, hub_price)
    df["cost_source"] = np.where(ns_cost > 0, "netsuite", np.where(hub_price > 0, "hub", "missing"))

    cls = dict(zip(inp.classes["class_id"], inp.classes["fullname"])) if not inp.classes.empty else {}
    df["category"] = df["class_id"].map(cls).fillna("Unclassified")
    return df


# ------------------------------------------------------------------ run

def run(as_of: date, mode: str = "full", baseline: date | None = None,
        raw_dir=None, plans_dir=None) -> dict:
    cfg = load_config()
    inp = load_inputs(as_of, raw_dir)
    plans_dir = plans_dir or PLANS_DIR
    lt_z = cfg["lead_time"]["z"]
    h = cfg["horizons"]

    active_dcs = set(inp.warehouses.loc[inp.warehouses["status"] == "Active", "code"])
    dq_rows: list[dict] = []

    # ---- universe: item x DC with demand history at an active DC, active inventory item
    dem = inp.demand[inp.demand["dc"].isin(active_dcs)]
    dem = dem[dem["item_id"].isin(inp.items["item_id"])].reset_index(drop=True)

    sim_end = add_months(month_start(as_of), h["stage3_months"]) - timedelta(days=1)
    n_days = (sim_end - as_of).days + 1 + EXTRA_SIM_DAYS
    f_months = h["stage3_months"] + EXTRA_SIM_DAYS // 28 + 2
    fc = forecast_all(dem, inp.month_cols, cfg, f_months)
    fc = fc[fc["forecast_method"] != "inactive"].reset_index(drop=True)

    keys = choose_vendor(inp, fc[["item_id", "dc"]])
    novendor = keys[keys["vendor_id"].isna()]
    for r in novendor.itertuples():
        dq_rows.append({"level": "item", "item_id": r.item_id, "dc": r.dc, "issue": "no_vendor",
                        "detail": "no PO in 12 months and no matching Hub Vendor Items row; not planned"})
    keys = keys.dropna(subset=["vendor_id"])
    keys["vendor_id"] = keys["vendor_id"].astype(int)

    df = fc.merge(keys, on=["item_id", "dc"], how="inner")
    df = item_params(inp, df)

    # ---- lanes
    lanes = build_lanes(df[["vendor_id", "dc"]], inp.po_receipts, inp.hub_lanes, inp.hub_vendors, inp.warehouses, cfg)
    df = df.merge(lanes, on=["vendor_id", "dc"], how="left")

    # ---- segmentation + safety stock
    seg = abc_xyz(df, df["unit_cost"], cfg)
    df = df.merge(seg, on=["item_id", "dc"], how="left")
    sl = cfg["service_levels"]
    df["service_level"] = df["segment"].map(sl).fillna(0.9)
    df["ss"] = [
        safety_stock(s, lt, rc, p)
        for s, lt, rc, p in zip(df["sigma_month"], df["lt_mean"], df["review_cycle_days"], df["service_level"])
    ]

    # ---- supply
    oh = inp.on_hand.set_index(["item_id", "dc"])
    df["on_hand"] = [float(oh["on_hand"].get((i, d), 0.0)) for i, d in zip(df["item_id"], df["dc"])]
    df["committed"] = [float(oh["committed"].get((i, d), 0.0)) for i, d in zip(df["item_id"], df["dc"])]
    opo = inp.open_po.copy()
    past_due = as_of + timedelta(days=cfg["lead_time"]["past_due_receipt_days"])
    exp = opo["expected_date"].dt.date
    opo["arrive"] = [e if pd.notna(e) and e >= as_of else past_due for e in exp]
    opo["day"] = [(a - as_of).days for a in opo["arrive"]]
    rec_by_key: dict[tuple, dict[int, float]] = {}
    for r in opo.itertuples():
        rec_by_key.setdefault((r.item_id, r.dc), {}).setdefault(r.day, 0.0)
        rec_by_key[(r.item_id, r.dc)][r.day] += float(r.open_qty)
    df["on_order"] = [sum(rec_by_key.get((i, d), {}).values()) for i, d in zip(df["item_id"], df["dc"])]

    # ---- simulate + build lines
    fcols = [f"f_{k}" for k in range(f_months)]
    month_keys = [add_months(month_start(as_of), k) for k in range(h["stage3_months"])]
    month_end_idx = [min((add_months(m, 1) - timedelta(days=1) - as_of).days, n_days - 1) for m in month_keys]
    lines, monthly = [], []
    for r in df.itertuples(index=False):
        rr = r._asdict()
        f = np.array([rr[c] for c in fcols])
        d = daily_demand(f, as_of, n_days)
        planned, traj = plan_item(
            as_of, d, r.on_hand, rec_by_key.get((r.item_id, r.dc), {}), r.ss,
            int(r.review_cycle_days), r.case_pack, r.moq_eaches,
        )
        wk_demand = max(d[:28].sum() / 4.0, 1e-9)
        for p in planned:
            need_by = as_of + timedelta(days=p["need_by_day"])
            dates = po_dates(need_by, as_of, r.lt_mean, int(r.lt_buffer_days), r.order_days)
            if dates["ecd"] > sim_end:
                continue
            lines.append({
                "item_id": r.item_id, "dc": r.dc, "vendor_id": r.vendor_id, **dates,
                "qty_each": p["qty_each"],
                "projected_on_hand_at_need_by": round(p["proj_before"], 1),
                "weeks_of_supply_at_arrival": round((p["proj_before"] + p["qty_each"]) / wk_demand, 1),
            })
        for k, m in enumerate(month_keys):
            monthly.append({"item_id": r.item_id, "dc": r.dc, "month": m.strftime("%Y-%m"),
                            "forecast_qty": round(float(f[k] if k > 0 else d[: month_end_idx[0] + 1].sum()), 1),
                            "projected_eom_on_hand": round(float(traj[month_end_idx[k]]), 1)})

    attrs = ["item_id", "dc", "vendor_id", "item_name", "item_uuid", "vendor_item_code", "category", "unit_cost",
             "case_pack", "moq_eaches", "lt_mean", "lt_sd", "lt_n", "lt_source", "lt_buffer_days",
             "cadence_days", "cadence_source", "order_days", "order_days_source", "cutoff", "timezone",
             "ss", "on_hand", "committed", "on_order", "forecast_method", "segment", "service_level",
             "case_pack_source", "moq_source", "cost_source", "vendor_source", "order_minimum", "order_min_unit"]
    L = pd.DataFrame(lines)
    vend_name = _vendor_names(inp)
    if not L.empty:
        L = L.merge(df[attrs].drop(columns=["vendor_id"]), on=["item_id", "dc"], how="left")
        L["vendor"] = L["vendor_id"].map(vend_name)
        L["qty_cases"] = (L["qty_each"] / L["case_pack"]).round(2)
        L["ext_cost"] = (L["qty_each"] * L["unit_cost"].fillna(0)).round(2)
        L = consolidate(L, cfg["ordering"]["consolidation_window_days"])
        L = _flags_and_order_min(L, inp)
        L["send_by"] = [
            f"{e} {c} {tz}" if isinstance(c, str) and c.strip() else f"{e} (no cutoff set) {tz}"
            for e, c, tz in zip(L["ecd"], L["cutoff"], L["timezone"])
        ]
        hv = inp.hub_vendors.dropna(subset=["ns_vendor_id"]).drop_duplicates("ns_vendor_id").set_index("ns_vendor_id")
        L["ordering_method"] = L["vendor_id"].map(hv["ordering_method"]) if "ordering_method" in hv else None
        L["orders_email"] = L["vendor_id"].map(hv["orders_email"]) if "orders_email" in hv else None
        L["vendor_abc"] = L["vendor_id"].map(hv["overall_abc"]) if "overall_abc" in hv else None

    M = pd.DataFrame(monthly).merge(
        df[["item_id", "dc", "vendor_id", "item_name", "category", "unit_cost"]], on=["item_id", "dc"], how="left")
    M["vendor"] = M["vendor_id"].map(vend_name)

    # ---- stages
    s1 = horizons.stage1(L, as_of, h["stage1_days"]) if not L.empty else L
    s2 = horizons.stage2(L, M, as_of, h["stage2_months"])
    s3 = horizons.stage3(L, M, as_of, h["stage3_months"])

    po_header = _po_header(s1) if not s1.empty else pd.DataFrame()
    dq = _data_quality(df, lanes, dq_rows)

    tables = {
        "po_plan": _order_cols(s1),
        "po_header": po_header,
        "rolling_3m": s2,
        "outlook_13m": s3,
        "all_planned_lines": _order_cols(L),
        "item_parameters": df[[c for c in attrs + ["sigma_month", "hist_12m", "n_active_months", "abc", "xyz",
                                                   "annual_forecast_cost"] if c in df.columns]],
        "lanes": lanes,
        "data_quality": dq,
    }

    summary = {
        "mode": mode,
        "item_dc_planned": int(len(df)),
        "lanes": int(len(lanes)),
        "stage1_po_count": int(s1["plan_po_id"].nunique()) if not s1.empty else 0,
        "stage1_lines": int(len(s1)),
        "stage1_cost": round(float(s1["ext_cost"].sum()), 2) if not s1.empty else 0.0,
        "stage1_expedite_lines": int(s1["expedite"].sum()) if not s1.empty else 0,
        "stage1_at_risk_lines": int(s1["at_risk"].sum()) if not s1.empty else 0,
        "stage2_cost": round(float(s2["planned_order_cost"].sum()), 2),
        "stage3_cost": round(float(s3["planned_order_cost"].sum()), 2),
        "lt_source_counts": lanes["lt_source"].value_counts().to_dict(),
        "forecast_method_counts": df["forecast_method"].value_counts().to_dict(),
    }

    if mode == "midmonth":
        base_date = baseline or as_of.replace(day=1)
        bpath = plans_dir / base_date.isoformat() / "all_planned_lines.csv"
        if not bpath.exists():
            raise FileNotFoundError(f"mid-month run needs the baseline plan at {bpath}")
        base = pd.read_csv(bpath)
        mm = cfg["midmonth"]
        locked = midmonth.reconcile_locked(base, inp.recent_pos, as_of, mm["placed_qty_tolerance"])
        # Compare only the window both plans cover: [as_of, baseline + stage1_days]. Lines after
        # that are simply the new tail of the rolling 30 days, not changes.
        window_end = pd.Timestamp(base_date + timedelta(days=h["stage1_days"]))
        changes = midmonth.diff_open(
            base[pd.to_datetime(base["ecd"]) <= window_end],
            s1[pd.to_datetime(s1["ecd"]) <= window_end] if not s1.empty else s1,
            as_of, mm["qty_change_tolerance"], mm["date_change_tolerance_days"])
        tables["locked_reconciliation"] = locked
        tables["changes"] = changes
        summary["baseline"] = base_date.isoformat()
        summary["locked_status_counts"] = locked["status"].value_counts().to_dict() if not locked.empty else {}
        summary["change_counts"] = changes["change_type"].value_counts().to_dict() if not changes.empty else {}

    manifest = {
        "mode": mode,
        "parameters": cfg,
        "source_row_counts": inp.row_counts,
        "summary": summary,
        "definitions": {
            "ecd": "date the PO must be created and sent to the vendor (by lane cutoff, DC timezone)",
            "delivery_date": "expected arrival = ECD + mean lead time",
            "delivery_date_p95": f"ECD + ceil(mean + {lt_z} x sd lead time); ~95% of POs arrive by this date",
            "need_by_date": "date projected inventory would fall below safety stock without this PO",
        },
    }
    write_plan(as_of, tables, manifest, plans_dir)
    return manifest


# ------------------------------------------------------------------ helpers

def _vendor_names(inp: Inputs) -> dict:
    names = {}
    if not inp.vendors_ns.empty:
        names.update(dict(zip(inp.vendors_ns["vendor_id"], inp.vendors_ns["companyname"].fillna(inp.vendors_ns["entityid"]))))
    hv = inp.hub_vendors.dropna(subset=["ns_vendor_id"])
    names.update(dict(zip(hv["ns_vendor_id"].astype(int), hv["vendor"])))
    return names


def _flags_and_order_min(L: pd.DataFrame, inp: Inputs) -> pd.DataFrame:
    po = L.groupby("plan_po_id").agg(po_cost=("ext_cost", "sum"), po_cases=("qty_cases", "sum"),
                                     order_minimum=("order_minimum", "first"), order_min_unit=("order_min_unit", "first"))
    def below(r):
        if pd.isna(r.order_minimum) or not r.order_min_unit:
            return None
        if r.order_min_unit == "$":
            return r.po_cost < r.order_minimum
        if r.order_min_unit == "Cases":
            return r.po_cases < r.order_minimum
        return None  # Pallets / Lbs need pallet and weight data: unchecked
    po["below_min"] = po.apply(below, axis=1)
    L = L.merge(po[["po_cost", "below_min"]], left_on="plan_po_id", right_index=True, how="left")

    def flags(r) -> str:
        f = []
        if r.expedite:
            f.append("expedite")
        if r.at_risk:
            f.append("at_risk")
        if r.below_min is True:
            f.append("below_min")
        if r.forecast_method == "new_item":
            f.append("new_sku")
        if r.lt_source not in ("lane",):
            f.append(f"lt_{r.lt_source}")
        if r.cadence_source != "hub":
            f.append(f"cadence_{r.cadence_source}")
        if r.order_days_source != "hub":
            f.append(f"order_days_{r.order_days_source}")
        if r.moq_source != "hub":
            f.append("moq_inferred")
        if r.cost_source == "missing":
            f.append("no_cost")
        return "|".join(f)
    L["flags"] = L.apply(flags, axis=1)
    return L


def _po_header(s1: pd.DataFrame) -> pd.DataFrame:
    g = s1.groupby("plan_po_id")
    h = g.agg(vendor_id=("vendor_id", "first"), vendor=("vendor", "first"), dc=("dc", "first"),
              ecd=("ecd", "first"), send_by=("send_by", "first"),
              delivery_date=("delivery_date", "max"), delivery_date_p95=("delivery_date_p95", "max"),
              earliest_need_by=("need_by_date", "min"),
              lines=("item_id", "count"), qty_each=("qty_each", "sum"), qty_cases=("qty_cases", "sum"),
              po_cost=("ext_cost", "sum"), expedite=("expedite", "any"), at_risk=("at_risk", "any"),
              below_min=("below_min", lambda s: bool(s.fillna(False).any())),
              order_minimum=("order_minimum", "first"), order_min_unit=("order_min_unit", "first"),
              lt_mean=("lt_mean", "first"), lt_sd=("lt_sd", "first"), lt_source=("lt_source", "first"),
              ordering_method=("ordering_method", "first"), orders_email=("orders_email", "first")).reset_index()
    h["po_cost"] = h["po_cost"].round(2)
    return h.sort_values(["ecd", "vendor", "dc"]).reset_index(drop=True)


PO_COLS = [
    "plan_po_id", "ecd", "send_by", "delivery_date", "delivery_date_p95", "need_by_date",
    "vendor", "vendor_id", "dc", "item_name", "item_id", "item_uuid", "vendor_item_code", "category",
    "qty_each", "qty_cases", "case_pack", "unit_cost", "ext_cost", "po_cost",
    "flags", "expedite", "at_risk", "below_min",
    "lt_mean", "lt_sd", "lt_n", "lt_source", "lt_buffer_days",
    "ss", "on_hand", "committed", "on_order", "projected_on_hand_at_need_by", "weeks_of_supply_at_arrival",
    "forecast_method", "segment", "service_level", "cadence_days", "order_days", "cutoff", "timezone",
    "ordering_method", "orders_email", "vendor_abc", "ecd_original",
]


def _order_cols(L: pd.DataFrame) -> pd.DataFrame:
    if L.empty:
        return L
    cols = [c for c in PO_COLS if c in L.columns] + [c for c in L.columns if c not in PO_COLS]
    out = L[cols].copy()
    out["ss"] = out["ss"].round(1)
    return out


def _data_quality(df: pd.DataFrame, lanes: pd.DataFrame, dq_rows: list[dict]) -> pd.DataFrame:
    rows = list(dq_rows)
    for r in lanes.itertuples():
        for field, src, ok in (("lead_time", r.lt_source, ("lane",)),
                               ("cadence", r.cadence_source, ("hub",)),
                               ("order_days", r.order_days_source, ("hub",))):
            if src not in ok:
                rows.append({"level": "lane", "vendor_id": r.vendor_id, "dc": r.dc, "issue": f"{field}_{src}",
                             "detail": f"{field} not curated in the Hub; using {src}"})
        if not r.in_hub:
            rows.append({"level": "lane", "vendor_id": r.vendor_id, "dc": r.dc, "issue": "lane_missing_in_hub",
                         "detail": "vendor x DC has POs in NetSuite but no Vendor Lanes row"})
        if r.order_minimum is None:
            rows.append({"level": "lane", "vendor_id": r.vendor_id, "dc": r.dc, "issue": "order_minimum_missing",
                         "detail": "no order minimum in the Hub; below-minimum check skipped"})
    for r in df.itertuples():
        if r.moq_source != "hub":
            rows.append({"level": "item", "item_id": r.item_id, "dc": r.dc, "vendor_id": r.vendor_id,
                         "issue": "moq_inferred", "detail": f"MOQ = case pack ({r.case_pack:g})"})
        if r.case_pack_source == "default_1":
            rows.append({"level": "item", "item_id": r.item_id, "dc": r.dc, "vendor_id": r.vendor_id,
                         "issue": "case_pack_missing", "detail": "no case pack in Hub or NetSuite; ordering in eaches"})
        if r.cost_source == "missing":
            rows.append({"level": "item", "item_id": r.item_id, "dc": r.dc, "vendor_id": r.vendor_id,
                         "issue": "cost_missing", "detail": "no NetSuite cost or Hub price; $ totals exclude it"})
    return pd.DataFrame(rows)
