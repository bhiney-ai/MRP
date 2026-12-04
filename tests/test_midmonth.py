from datetime import date

import pandas as pd

from mrp.plan.midmonth import diff_open, reconcile_locked

AS_OF = date(2026, 12, 15)


def _line(item, ecd, qty, vendor=1, dc="EWR"):
    return {"plan_po_id": f"{vendor}-{dc}-{ecd:%Y%m%d}", "vendor_id": vendor, "dc": dc, "item_id": item,
            "ecd": ecd, "delivery_date": ecd, "need_by_date": ecd, "qty_each": qty, "ext_cost": qty * 1.0,
            "vendor": "V", "item_name": f"item{item}", "item_uuid": f"u{item}", "vendor_item_code": ""}


def test_reconcile_locked_statuses():
    base = pd.DataFrame([_line(1, date(2026, 12, 3), 100), _line(2, date(2026, 12, 8), 100),
                         _line(3, date(2026, 12, 10), 100), _line(4, date(2026, 12, 20), 100)])
    recent = pd.DataFrame({"vendor_id": [1, 1], "dc": ["EWR", "EWR"], "item_id": [1, 2], "qty": [105, 40],
                           "tranid": ["PO1", "PO2"]})
    out = reconcile_locked(base, recent, AS_OF, 0.10).set_index("item_id")
    assert out.loc[1, "status"] == "placed"
    assert out.loc[2, "status"] == "qty_variance"
    assert out.loc[3, "status"] == "missed"
    assert 4 not in out.index  # not locked: ECD after the 15th


def test_diff_open_change_types():
    base = pd.DataFrame([_line(1, date(2026, 12, 18), 100), _line(2, date(2026, 12, 18), 100),
                         _line(3, date(2026, 12, 22), 100), _line(4, date(2026, 12, 22), 100),
                         _line(9, date(2026, 12, 5), 100)])
    new = pd.DataFrame([_line(1, date(2026, 12, 18), 102), _line(2, date(2026, 12, 18), 160),
                        _line(3, date(2026, 12, 29), 100), _line(5, date(2026, 12, 21), 50)])
    out = diff_open(base, new, AS_OF, 0.05, 2).set_index("item_id")
    assert out.loc[1, "change_type"] == "unchanged"
    assert out.loc[2, "change_type"] == "qty_changed" and out.loc[2, "qty_delta"] == 60
    assert out.loc[3, "change_type"] == "date_changed" and out.loc[3, "ecd_shift_days"] == 7
    assert out.loc[4, "change_type"] == "cancelled"
    assert out.loc[5, "change_type"] == "added"
    assert 9 not in out.index  # locked line, not part of the open diff
