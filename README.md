# Odeko Buy Plan (MRP)

Turns NetSuite demand and supply plus Vendor Hub ordering rules into a dated buy plan. Every
planned PO has an **ECD** (the date it must be created and sent to the vendor) and a **delivery date**.
Both are set from the vendor lane's lead-time mean and standard deviation.

| Stage | File | What it is |
|---|---|---|
| 1 | `po_plan.csv` / `po_header.csv` | Every PO line / PO with an ECD in the next 30 days, including overdue ECDs (`expedite`) |
| 2 | `rolling_3m.csv` | Vendor × DC × item × month for the current month + 2: forecast, planned orders, planned receipts, projected month-end on hand |
| 3 | `outlook_13m.csv` | Vendor × DC × category × month for 13 months: forecast and planned buys in qty and $ (for budget/OTB) |

The plan refreshes twice a month:
- **1st**: a full rebuild.
- **15th**: re-plans the back half of the month. POs from the 1st with an ECD before the 15th are
  locked and reconciled against NetSuite (`placed` / `qty_variance` / `missed`). Everything after
  the 15th is re-planned with fresh on-hand, open POs and demand, then diffed against the 1st
  (`changes.csv`: qty_changed, date_changed, added, cancelled, unchanged).

## How dates are set

```
need_by_date      = first day projected inventory would fall below safety stock
lt_buffer_days    = ceil(lt_mean + 1.65 × lt_sd)                     # z in config/planning.yaml
ECD               = latest lane order day on/before (need_by − lt_buffer_days)
                    (if that's already past: next order day from today, flagged expedite)
delivery_date     = ECD + lt_mean           expected arrival
delivery_date_p95 = ECD + lt_buffer_days    ~95% of POs arrive by this (≤ need_by unless expedite)
send_by           = ECD at the lane's cutoff time in the DC's timezone
```

**Lead time per vendor × DC.** Computed from NetSuite as days from PO date to first receipt, over
the trailing 12 months. Falls back in this order:
1. lane with ≥ 3 POs
2. vendor across all DCs with ≥ 3 POs
3. Hub lane mean LT (sd = 25% of mean)
4. Hub vendor mean LT
5. default of 14 days

`lt_source` says which one was used.

**Safety stock** covers demand variability only: `z(service level) × σ_daily × √(LT + review)`.
Service level is set by ABC×XYZ segment. Lead-time variability is covered by the ECD buffer, so
it isn't counted twice.

**Quantities.** Order-up-to safety stock plus one review cycle of demand. Rounded up to the case
pack, then to the MOQ. Lines for one vendor × DC whose ECDs fall within 7 days are combined into a
single PO at the earliest ECD. A PO below the lane's order minimum ($ or cases) is flagged
`below_min`.

**Forecast.** Monthly, per item × DC, from 24 months of NetSuite fulfillments (eaches):
- `seasonal`: year-over-year correlation ≥ 0.7; multiplicative indices + SES
- `ses`: stable demand
- `croston_sba`: > 30% zero months
- `new_item`: < 3 months of history

## Where parameters come from

| Parameter | Source | If missing |
|---|---|---|
| Order days, cutoff, cadence, review cycle, order minimum | Vendor Hub → Vendor Lanes ✍️ | Order days and cadence are inferred from NetSuite PO history; otherwise Mon–Fri / 14 days |
| Case pack, MOQ, vendor item code | Vendor Hub → Vendor Items | Case pack: NetSuite purchase unit. MOQ: one case |
| Ordering method, orders email, vendor ABC | Vendor Hub → Vendors | blank |
| Timezone | Vendor Hub → Warehouses | — |
| Demand, on hand, open POs, lead-time history, cost | NetSuite | — |

Every inferred value is flagged on the PO line (`flags`) and listed in `data_quality.csv`, so the
gaps can be curated in the Hub. Curated values always win.

## Data contract (for apps)

`data/plans/latest.json` points at the newest plan folder. Each `data/plans/<as_of>/` contains:

| File | Grain | Notes |
|---|---|---|
| `manifest.json` | run | as_of, mode, parameters used, source row counts, summary, column lists |
| `po_plan` | PO line, ECD ≤ as_of + 30d | Key: `plan_po_id` + `item_id` |
| `po_header` | PO, ECD ≤ as_of + 30d | Key: `plan_po_id` = `<ns_vendor_id>-<DC>-<ECD yyyymmdd>` |
| `all_planned_lines` | PO line, full 13 months | The baseline the 15th diffs against |
| `rolling_3m` | vendor × DC × item × month | Stage 2 |
| `outlook_13m` | vendor × DC × category × month | Stage 3 |
| `item_parameters` | item × DC | Forecast method, segment, SS, LT, case pack, sources |
| `lanes` | vendor × DC | LT mean/sd/n/source, buffer, cadence, order days, cutoff, minimum |
| `data_quality` | issue | Gaps to curate in the Vendor Hub |
| `changes`, `locked_reconciliation` | 15th only | Mid-month diff and planned-vs-placed check |

Every table is written as both `.csv` and `.parquet`, with the same columns. Quantities are in
eaches (`qty_cases` = eaches ÷ case pack), and $ is at NetSuite unit cost.

## Running it

```bash
pip install -e .[dev]
pytest
# 1. extract (see docs/EXTRACT.md) into data/raw/<as_of>/
# 2. build
mrp run --as-of 2026-12-01 --mode full
mrp run --as-of 2026-12-15 --mode midmonth --baseline 2026-12-01
```

`docs/SCHEDULE.md` describes the twice-monthly scheduled run.
