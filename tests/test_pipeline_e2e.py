"""Full + mid-month run on a small synthetic raw folder shaped exactly like the real extracts."""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from mrp.extract.queries import demand_month_list
from mrp.pipeline import run

WH = {"EWR": "a" * 32, "ATL": "b" * 32, "SFO": "c" * 32}
VEND = {101: "1" * 32, 202: "2" * 32}


def _url(i):
    return f"https://app.notion.com/p/{i}"


def make_raw(raw: Path, as_of: date, on_hand_scale=1.0, recent=None):
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    months = demand_month_list(as_of, 24)
    rows = []
    # item 1: steady 3000/mo at EWR (vendor 101). item 2: lumpy at ATL (vendor 202).
    # item 3: steady at EWR but only bought via Hub mapping (no NS PO history). item 4: closed DC.
    for item, dc, gen in [(1, "EWR", lambda: rng.normal(3000, 200)),
                          (2, "ATL", lambda: rng.choice([0, 0, 800])),
                          (3, "EWR", lambda: rng.normal(500, 50)),
                          (1, "SFO", lambda: 400.0)]:
        r = {"item_id": item, "dc": dc}
        for m in months:
            r[f"m_{m:%Y_%m}"] = max(gen(), 0)
        rows.append(r)
    dem = pd.DataFrame(rows)
    cols = [c for c in dem.columns if c.startswith("m_")]
    for k in range(4):
        dem[["item_id", "dc"] + cols[k * 6:(k + 1) * 6]].to_csv(raw / f"demand_{k + 1}.csv", index=False)

    po = []
    pid = 1000
    for k in range(20):
        d = as_of - timedelta(days=360 - 14 * k)
        d -= timedelta(days=d.weekday())  # Mondays
        po.append({"po_id": pid, "vendor_id": 101, "dc": "EWR", "po_date": d.strftime("%m/%d/%Y"),
                   "first_rcpt_date": (d + timedelta(days=int(rng.integers(8, 13)))).strftime("%m/%d/%Y")})
        pid += 1
    for k in range(2):
        d = as_of - timedelta(days=200 - 60 * k)
        po.append({"po_id": pid, "vendor_id": 202, "dc": "ATL", "po_date": d.strftime("%m/%d/%Y"),
                   "first_rcpt_date": (d + timedelta(days=20)).strftime("%m/%d/%Y")})
        pid += 1
    pd.DataFrame(po).to_csv(raw / "po_receipts.csv", index=False)

    pd.DataFrame({"item_id": [1, 2, 3], "dc": ["EWR", "ATL", "EWR"],
                  "on_hand": [2500 * on_hand_scale, 400 * on_hand_scale, 900 * on_hand_scale],
                  "committed": [100, 0, 0], "available": [2400, 400, 900]}).to_csv(raw / "on_hand.csv", index=False)
    pd.DataFrame({"po_id": [5000], "tranid": ["PO5000"], "vendor_id": [101],
                  "po_date": [(as_of - timedelta(days=3)).strftime("%m/%d/%Y")], "item_id": [1], "dc": ["EWR"],
                  "open_qty": [1200], "expected_date": [(as_of + timedelta(days=6)).strftime("%m/%d/%Y")],
                  "line_amount": [600]}).to_csv(raw / "open_po_lines.csv", index=False)
    pd.DataFrame({"item_id": [1, 2], "dc": ["EWR", "ATL"], "vendor_id": [101, 202], "n_pos": [20, 2],
                  "qty": [60000, 1600], "amount": [30000, 3200],
                  "last_po_date": ["11/20/2026", "09/01/2026"]}).to_csv(raw / "item_vendor_history.csv", index=False)
    pd.DataFrame({"item_id": [1, 2, 3], "item_name": ["Cup 12oz", "Syrup", "Lid"],
                  "item_uuid": ["UUID-1", "uuid-2", "uuid-3"], "class_id": [1, 2, 1], "unit_cost": [0.5, 4.0, 0.03],
                  "shelf_life_days": [None, 180, None], "ns_min_order": [0, 0, 0], "purchase_unit_id": [19, 15, 16],
                  "purchase_unit_eaches": [24, 1, 1000], "isinactive": ["F"] * 3}).to_csv(raw / "items.csv", index=False)
    pd.DataFrame({"vendor_id": [101, 202], "entityid": ["V101", "V202"], "companyname": ["Cups Co", "Syrup Co"]}
                 ).to_csv(raw / "vendors_ns.csv", index=False)
    pd.DataFrame({"class_id": [1, 2], "name": ["Disposables", "Syrups"],
                  "fullname": ["Disposables", "Beverage : Syrups"]}).to_csv(raw / "classes.csv", index=False)
    (recent if recent is not None else pd.DataFrame(
        columns=["po_id", "tranid", "vendor_id", "po_date", "status", "item_id", "dc", "qty", "amount"])
     ).to_csv(raw / "recent_pos.csv", index=False)

    pd.DataFrame({"url": [_url(v) for v in WH.values()], "code": list(WH), "looker_location": ["EWR1", "ATL1", "SFO1"],
                  "status": ["Active", "Active", "Closed"],
                  "timezone": ["America/New_York", "America/New_York", "America/Los_Angeles"],
                  "region": ["Northeast", "Southeast", "West"]}).to_csv(raw / "warehouses.csv", index=False)
    pd.DataFrame({"url": [_url(VEND[101]), _url(VEND[202])], "vendor": ["Cups Co (Hub)", "Syrup Co (Hub)"],
                  "ns_vendor_id": ["101", "202"], "status": ["Active", "Active"], "overall_abc": ["A", "C"],
                  "hub_lt_mean": [10, 25], "otif": [0.9, 0.8], "fill_rate": [0.98, 0.9],
                  "ordering_method": ["Email", "Portal"], "orders_email": ["po@cups.test", None],
                  "payment_terms": ["Net 30", "Net 30"], "primary_category": [None, None]}
                 ).to_csv(raw / "hub_vendors.csv", index=False)
    pd.DataFrame({"url": [_url("d" * 32)], "lane": ["Cups Co · EWR"], "vendor_ref": [json.dumps([_url(VEND[101])])],
                  "warehouse_ref": [json.dumps([_url(WH["EWR"])])], "order_days": [json.dumps(["Mon", "Wed"])],
                  "cutoff": ["14:00"], "cadence": [None], "review_cycle_days": [None], "order_minimum": [5000],
                  "order_min_unit": ["$"], "hub_lt_mean": [10], "po_count_6m": [12]}
                 ).to_csv(raw / "hub_lanes.csv", index=False)
    pd.DataFrame({"url": [_url("e" * 32), _url("f" * 32)], "item": ["Cup 12oz", "Lid"], "item_uuid": ["uuid-1", "uuid-3"],
                  "vendor_ref": [json.dumps([_url(VEND[101])])] * 2, "vendor_item_code": ["C12", "L1"],
                  "case_pack": [1000, 1000], "moq": [None, None], "moq_unit": [None, None],
                  "purchase_price": [0.5, 0.03], "warehouse_refs": [json.dumps([_url(WH["EWR"])])] * 2}
                 ).to_csv(raw / "hub_items.csv", index=False)


def test_full_then_midmonth(tmp_path):
    raw_root, plans = tmp_path / "raw", tmp_path / "plans"
    d1, d15 = date(2026, 12, 1), date(2026, 12, 15)
    make_raw(raw_root / d1.isoformat(), d1)
    m = run(d1, "full", raw_dir=raw_root / d1.isoformat(), plans_dir=plans)
    s = m["summary"]
    assert s["item_dc_planned"] == 3          # SFO (closed) dropped
    assert s["stage1_lines"] > 0

    po = pd.read_csv(plans / d1.isoformat() / "po_plan.csv", parse_dates=["ecd", "delivery_date", "delivery_date_p95", "need_by_date"])
    assert set(po["dc"]) <= {"EWR", "ATL"}
    assert (po["ecd"] <= pd.Timestamp(d1 + timedelta(days=30))).all()
    ewr = po[po["vendor_id"] == 101]
    assert set(ewr["ecd"].dt.strftime("%a")) <= {"Mon", "Wed"}             # Hub order days honoured
    assert (ewr["qty_each"] % 1000 == 0).all()                              # Hub case pack 1000
    assert (ewr["lt_source"] == "lane").all()
    assert (ewr["send_by"].str.contains("14:00 America/New_York")).all()
    ok = ~po["expedite"]
    assert (po.loc[ok, "delivery_date_p95"] <= po.loc[ok, "need_by_date"]).all()
    assert (po["delivery_date"] - po["ecd"]).dt.days.equals(po["lt_mean"].round().astype(int))
    atl = po[po["vendor_id"] == 202]
    if len(atl):
        assert (atl["lt_source"] == "hub_lane").sum() == 0 and (atl["lt_source"] == "hub_vendor").all()

    for f in ("po_header", "rolling_3m", "outlook_13m", "data_quality", "lanes", "manifest"):
        assert (plans / d1.isoformat() / (f + (".json" if f == "manifest" else ".csv"))).exists()
    r3 = pd.read_csv(plans / d1.isoformat() / "rolling_3m.csv")
    assert set(r3["month"]) <= {"2026-12", "2027-01", "2027-02"}
    o13 = pd.read_csv(plans / d1.isoformat() / "outlook_13m.csv")
    assert o13["month"].nunique() == 13
    dq = pd.read_csv(plans / d1.isoformat() / "data_quality.csv")
    assert "moq_inferred" in set(dq["issue"])

    # ---- the 15th: one baseline PO was placed, demand ran hotter (lower on hand)
    base = pd.read_csv(plans / d1.isoformat() / "all_planned_lines.csv")
    first = base.sort_values("ecd").iloc[0]
    recent = pd.DataFrame({"po_id": [7000], "tranid": ["PO7000"], "vendor_id": [first["vendor_id"]],
                           "po_date": ["12/05/2026"], "status": ["B"], "item_id": [first["item_id"]],
                           "dc": [first["dc"]], "qty": [first["qty_each"]], "amount": [1.0]})
    make_raw(raw_root / d15.isoformat(), d15, on_hand_scale=0.6, recent=recent)
    m2 = run(d15, "midmonth", baseline=d1, raw_dir=raw_root / d15.isoformat(), plans_dir=plans)
    out = plans / d15.isoformat()
    assert (out / "changes.csv").exists() and (out / "locked_reconciliation.csv").exists()
    lock = pd.read_csv(out / "locked_reconciliation.csv")
    if len(lock):
        assert set(lock["status"]) <= {"placed", "qty_variance", "missed"}
    assert m2["summary"]["baseline"] == "2026-12-01"
    latest = json.loads((plans / "latest.json").read_text())
    assert latest["as_of"] == "2026-12-15" and latest["mode"] == "midmonth"
