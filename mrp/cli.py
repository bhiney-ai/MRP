"""mrp command line.

  mrp extract-plan --as-of 2026-12-04 [--step 1|2] [--since 2026-12-01]   print the queries to run
  mrp ingest --as-of 2026-12-04 --name demand_1 FILE [FILE ...]            save result pages to CSV
  mrp extract-status --as-of 2026-12-04                                    which extracts are complete
  mrp run --as-of 2026-12-04 --mode full|midmonth [--baseline 2026-12-01]  build the plan
  mrp check --as-of 2026-12-04                                             sanity-check a built plan
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from mrp.config import RAW_DIR, load_config


def _date(s: str) -> date:
    return date.fromisoformat(s)


def cmd_extract_plan(a) -> None:
    from mrp.extract import queries as q

    if a.step == 1:
        exts = q.step1_extracts()
    else:
        raw = RAW_DIR / a.as_of.isoformat()
        locs = pd.read_csv(raw / "locations.csv")
        whs = pd.read_csv(raw / "warehouses.csv")
        loc_map = q.build_location_map(locs, whs)
        cfg = load_config()
        exts = q.step2_extracts(
            a.as_of, loc_map,
            history_months=cfg["forecast"]["history_months"],
            lt_lookback_months=cfg["lead_time"]["lookback_months"],
            since=a.since,
            months_per_demand_query=a.months_per_demand_query,
        )
        (raw / "location_map.json").write_text(json.dumps({str(k): v for k, v in sorted(loc_map.items())}, indent=1))
    out = [e.to_dict() for e in exts]
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"wrote {len(out)} extracts to {a.out}")
    else:
        print(json.dumps(out, indent=1))


def cmd_ingest(a) -> None:
    from mrp.extract.ingest import ingest

    p = ingest(a.as_of.isoformat(), a.name, [Path(f) for f in a.files])
    print(f"{a.name}: {len(pd.read_csv(p)) if p.stat().st_size > 1 else 0} rows -> {p}")


def cmd_extract_status(a) -> None:
    from mrp.extract.ingest import extract_status

    print(extract_status(a.as_of.isoformat()).to_string(index=False))


def cmd_run(a) -> None:
    from mrp.pipeline import run

    manifest = run(a.as_of, mode=a.mode, baseline=a.baseline)
    print(json.dumps(manifest["summary"], indent=1, default=str))


def cmd_check(a) -> None:
    from mrp.config import PLANS_DIR, WEEKDAYS

    d = PLANS_DIR / a.as_of.isoformat()
    po = pd.read_csv(d / "po_plan.csv", parse_dates=["ecd", "delivery_date", "delivery_date_p95", "need_by_date"])
    problems = []
    for c in ("ecd", "delivery_date", "need_by_date"):
        n = int(po[c].isna().sum())
        if n:
            problems.append(f"{n} rows missing {c}")
    ok = ~po["expedite"].astype(bool)
    n = int((po.loc[ok, "delivery_date_p95"] > po.loc[ok, "need_by_date"]).sum())
    if n:
        problems.append(f"{n} non-expedite rows with delivery_date_p95 > need_by_date")
    days = po["order_days"].fillna("Mon|Tue|Wed|Thu|Fri").str.split("|")
    bad = [i for i, (e, od) in enumerate(zip(po["ecd"], days)) if WEEKDAYS[e.weekday()] not in od]
    if bad:
        problems.append(f"{len(bad)} rows with ECD outside lane order days")
    if problems:
        print("FAIL\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"OK: {len(po)} stage-1 lines, {po['plan_po_id'].nunique()} POs")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mrp")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("extract-plan")
    s.add_argument("--as-of", type=_date, required=True)
    s.add_argument("--step", type=int, choices=[1, 2], default=2)
    s.add_argument("--since", type=_date, default=None)
    s.add_argument("--out", default=None)
    s.add_argument("--months-per-demand-query", type=int, default=6)
    s.set_defaults(fn=cmd_extract_plan)

    s = sub.add_parser("ingest")
    s.add_argument("--as-of", type=_date, required=True)
    s.add_argument("--name", required=True)
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("extract-status")
    s.add_argument("--as-of", type=_date, required=True)
    s.set_defaults(fn=cmd_extract_status)

    s = sub.add_parser("run")
    s.add_argument("--as-of", type=_date, required=True)
    s.add_argument("--mode", choices=["full", "midmonth"], default="full")
    s.add_argument("--baseline", type=_date, default=None, help="as_of of the plan to diff against (midmonth)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("check")
    s.add_argument("--as-of", type=_date, required=True)
    s.set_defaults(fn=cmd_check)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
