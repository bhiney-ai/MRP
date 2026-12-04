from datetime import date

import numpy as np
import pandas as pd

from mrp.config import load_config
from mrp.extract.queries import build_location_map, demand_month_list, step2_extracts
from mrp.model.forecast import forecast_series
from mrp.model.leadtime import build_lanes, infer_cadence_days, infer_order_days
from mrp.model.segment import safety_stock

CFG = load_config()


def test_forecast_method_selection():
    flat = np.full(24, 100.0) + np.random.default_rng(1).normal(0, 5, 24)
    assert forecast_series(flat, 12, CFG, 13)["method"] == "ses"
    lumpy = np.array([0, 0, 50, 0, 0, 0, 40, 0, 0, 0, 0, 60] * 2, float)
    r = forecast_series(lumpy, 12, CFG, 13)
    assert r["method"] == "croston_sba" and 0 < r["f"][0] < 50
    assert forecast_series(np.r_[np.zeros(22), 30, 40], 12, CFG, 13)["method"] == "new_item"
    assert forecast_series(np.r_[np.full(12, 50.0), np.zeros(12)], 12, CFG, 13)["method"] == "inactive"
    season = 100 + 60 * np.sin(np.arange(24) * 2 * np.pi / 12)
    r = forecast_series(season, 12, CFG, 13)
    assert r["method"] == "seasonal"
    # forecast for month 12 ahead repeats month 0 ahead (same calendar month)
    assert abs(r["f"][0] - r["f"][12]) < 1e-6
    assert abs(r["f"][0] - season[0]) / season[0] < 0.25


def test_safety_stock_scales_with_sigma_and_time():
    a = safety_stock(100, 10, 14, 0.95)
    assert a > 0
    assert safety_stock(200, 10, 14, 0.95) == 2 * a
    assert safety_stock(100, 10, 14, 0.99) > a
    assert safety_stock(0, 10, 14, 0.95) == 0


def test_cadence_and_order_day_inference():
    weekly = pd.Series(pd.date_range("2026-01-05", periods=20, freq="7D"))  # Mondays
    assert infer_cadence_days(weekly, CFG["ordering"]["cadence_buckets"])[0] == 7
    monthly = pd.Series(pd.date_range("2026-01-05", periods=6, freq="30D"))
    assert infer_cadence_days(monthly, CFG["ordering"]["cadence_buckets"])[0] == 30
    assert infer_cadence_days(weekly[:2], CFG["ordering"]["cadence_buckets"])[0] is None
    assert infer_order_days(weekly, 0.15) == ["Mon"]


def test_lane_lead_time_fallbacks():
    por = pd.DataFrame({
        "vendor_id": [1] * 5 + [2] * 2 + [2] * 2,
        "dc": ["EWR"] * 5 + ["EWR"] * 2 + ["ATL"] * 2,
        "po_date": pd.to_datetime(["2026-01-05"] * 9),
        "lt_days": [10, 12, 8, 11, 9, 5, 7, 6, 8],
    })
    lanes_needed = pd.DataFrame({"vendor_id": [1, 2, 3, 4], "dc": ["EWR", "EWR", "EWR", "EWR"]})
    hub_lanes = pd.DataFrame({"vendor_id": [3], "dc": ["EWR"], "hub_lt_mean": [20.0], "order_days": [["Tue"]],
                              "cadence": [None], "review_cycle_days": [None], "cutoff": ["14:00"],
                              "order_minimum": [500.0], "order_min_unit": ["$"]})
    hub_vendors = pd.DataFrame({"ns_vendor_id": [4], "hub_lt_mean": [9.0]})
    wh = pd.DataFrame({"code": ["EWR"], "timezone": ["America/New_York"], "status": ["Active"]})
    out = build_lanes(lanes_needed, por, hub_lanes, hub_vendors, wh, CFG).set_index("vendor_id")
    assert out.loc[1, "lt_source"] == "lane" and out.loc[1, "lt_mean"] == 10
    assert out.loc[2, "lt_source"] == "vendor" and out.loc[2, "lt_n"] == 4
    assert out.loc[3, "lt_source"] == "hub_lane" and out.loc[3, "lt_sd"] == 5.0
    assert out.loc[3, "order_days"] == ["Tue"] and out.loc[3, "order_days_source"] == "hub"
    assert out.loc[4, "lt_source"] == "hub_vendor"
    # buffer = ceil(mean + 1.65 sd)
    r = out.loc[1]
    assert r["lt_buffer_days"] == int(np.ceil(r["lt_mean"] + 1.65 * r["lt_sd"]))


def test_location_map_rolls_up_to_hub_dc():
    locs = pd.DataFrame({
        "id": [324, 326, 323, 316, 78, 94, 60],
        "name": ["MDT1", "MDT1-VA", "PWM1-Service", "FSTruck-PWM1-11", "SEA1", "SEA1 (WA)", "Corporate"],
        "parent": [None, 324, None, 323, None, 78, None],
    })
    wh = pd.DataFrame({"code": ["MDT", "SEA", "PWM"], "looker_location": ["MDT1", "SEA1", "PWM1"]})
    m = build_location_map(locs, wh)
    assert m == {324: "MDT", 326: "MDT", 78: "SEA", 94: "SEA"}


def test_query_generation_months_and_chunks():
    months = demand_month_list(date(2026, 12, 4), 24)
    assert months[0] == date(2024, 12, 1) and months[-1] == date(2026, 11, 1)
    ex = step2_extracts(date(2026, 12, 4), {324: "MDT", 78: "SEA"})
    names = [e.name for e in ex]
    assert names[:4] == ["demand_1", "demand_2", "demand_3", "demand_4"]
    assert "m_2024_12" in ex[0].query and "m_2026_11" in ex[3].query
    assert "WHEN tl.location IN (324) THEN 'MDT'" in ex[0].query
