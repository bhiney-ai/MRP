from datetime import date, timedelta

import numpy as np
import pandas as pd

from mrp.plan.po_builder import (
    consolidate, daily_demand, plan_item, po_dates, round_order_qty, snap_back, snap_forward,
)

AS_OF = date(2026, 12, 4)  # Friday


def test_snap_back_and_forward_respect_order_days():
    sat = date(2026, 12, 12)
    assert snap_back(sat, ["Mon", "Tue", "Wed", "Thu", "Fri"]) == date(2026, 12, 11)
    assert snap_back(sat, ["Tue"]) == date(2026, 12, 8)
    assert snap_forward(sat, ["Tue"]) == date(2026, 12, 15)
    assert snap_back(sat, []) == date(2026, 12, 11)  # empty -> Mon-Fri


def test_po_dates_basic_buffer():
    # mean 10, sd 2, z 1.65 -> buffer ceil(13.3) = 14
    need_by = date(2027, 1, 15)  # Friday
    r = po_dates(need_by, AS_OF, lt_mean=10, buffer_days=14, order_days=["Mon", "Wed"])
    # raw ECD = Jan 1 (Fri) -> back to Wed Dec 30
    assert r["ecd"] == date(2026, 12, 30)
    assert r["ecd"].weekday() in (0, 2)
    assert r["delivery_date"] == r["ecd"] + timedelta(days=10)
    assert r["delivery_date_p95"] == r["ecd"] + timedelta(days=14)
    assert r["delivery_date_p95"] <= need_by
    assert not r["expedite"] and not r["at_risk"]


def test_po_dates_expedite_when_ecd_in_past():
    need_by = AS_OF + timedelta(days=5)
    r = po_dates(need_by, AS_OF, lt_mean=10, buffer_days=14, order_days=["Mon", "Tue", "Wed", "Thu", "Fri"])
    assert r["expedite"]
    assert r["ecd"] == AS_OF  # Friday is an order day
    assert r["at_risk"]       # even ordering today misses the need-by date


def test_ecd_always_on_order_day_and_before_buffer():
    rng = np.random.default_rng(0)
    for _ in range(200):
        need_by = AS_OF + timedelta(days=int(rng.integers(20, 300)))
        buf = int(rng.integers(3, 40))
        days = list(rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri"], size=int(rng.integers(1, 5)), replace=False))
        r = po_dates(need_by, AS_OF, 5, buf, days)
        assert r["ecd"].strftime("%a") in days
        if not r["expedite"]:
            assert r["ecd"] <= need_by - timedelta(days=buf)
            assert (need_by - timedelta(days=buf) - r["ecd"]).days < 7


def test_round_order_qty_cases_and_moq():
    assert round_order_qty(0, 12, 12) == 0
    assert round_order_qty(1, 12, None) == 12
    assert round_order_qty(25, 12, None) == 36
    assert round_order_qty(25, 12, 120) == 120
    assert round_order_qty(25, 12, 100) == 108  # MOQ rounded up to whole cases
    assert round_order_qty(5.5, None, None) == 6


def test_daily_demand_sums_to_month():
    f = np.array([310.0, 620.0, 280.0])
    d = daily_demand(f, date(2026, 12, 1), 31 + 31 + 28)
    assert abs(d[:31].sum() - 310) < 1e-6
    assert abs(d[31:62].sum() - 620) < 1e-6
    assert abs(d[62:].sum() - 280) < 1e-6


def test_plan_item_never_breaches_ss_after_first_order_and_respects_receipts():
    d = np.full(120, 10.0)
    lines, traj = plan_item(AS_OF, d, on_hand=100, receipts={5: 50}, ss=30, cycle_days=14, case_pack=12, moq_eaches=None)
    assert lines, "should plan at least one PO"
    # day 0..: 100 -10/day; +50 on day 5 -> first breach below 30 after 12 days
    assert lines[0]["need_by_day"] == 12
    assert all(l["qty_each"] % 12 == 0 for l in lines)
    assert traj[lines[0]["need_by_day"]:].min() >= 30 - 1e-9


def test_plan_item_no_demand_no_orders():
    lines, _ = plan_item(AS_OF, np.zeros(60), 0, {}, 0, 14, 1, None)
    assert lines == []


def test_consolidate_groups_within_window():
    base = dict(vendor_id=1, dc="EWR", lt_mean=7.0, lt_buffer_days=10)
    rows = [
        {**base, "item_id": 1, "ecd": date(2026, 12, 7), "delivery_date": None, "delivery_date_p95": None},
        {**base, "item_id": 2, "ecd": date(2026, 12, 10), "delivery_date": None, "delivery_date_p95": None},
        {**base, "item_id": 3, "ecd": date(2026, 12, 15), "delivery_date": None, "delivery_date_p95": None},
        {**base, "dc": "ATL", "item_id": 4, "ecd": date(2026, 12, 8), "delivery_date": None, "delivery_date_p95": None},
    ]
    out = consolidate(pd.DataFrame(rows), window_days=7)
    ids = dict(zip(out["item_id"], out["plan_po_id"]))
    assert ids[1] == ids[2] == "1-EWR-20261207"
    assert ids[3] == "1-EWR-20261215"
    assert ids[4] == "1-ATL-20261208"
    moved = out[out["item_id"] == 2].iloc[0]
    assert moved["ecd"] == date(2026, 12, 7) and moved["ecd_original"] == date(2026, 12, 10)
    assert moved["delivery_date"] == date(2026, 12, 14)
