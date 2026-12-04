# Scheduled refresh (1st and 15th)

Two scheduled Claude Code tasks run this runbook in a fresh cloud session with the NetSuite and
Notion connectors:

| When (America/New_York) | Mode |
|---|---|
| 1st of the month, 06:07 | `full` |
| 15th of the month, 06:07 | `midmonth`, baseline = the plan from the 1st |

## Steps

1. `pip install -e .[dev] && pytest -q`. Stop and report if tests fail.
2. Set `AS_OF` to today's date. On the 15th, set `BASELINE` to the newest `data/plans/<YYYY-MM-01>` on `main`.
   If that folder is missing, run `full` instead and say so.
3. Extract raw data with `docs/EXTRACT.md`. On the 15th, pass `--since $BASELINE` to step 2.
4. Run `mrp extract-status --as-of $AS_OF`. Every extract must be complete.
5. Run one of:
   - `mrp run --as-of $AS_OF --mode full`
   - `mrp run --as-of $AS_OF --mode midmonth --baseline $BASELINE`
6. `mrp check --as-of $AS_OF` (fails the run if any of these is false):
   - every `po_plan` row has `ecd`, `delivery_date` and `need_by_date`
   - non-expedite rows have `delivery_date_p95 <= need_by_date`
   - ECD weekdays are within each lane's `order_days`
7. Commit `data/raw/$AS_OF` and `data/plans/$AS_OF` (+ `latest.json`) to branch
   `buyplan/$AS_OF` and open a draft PR into `main`. Use this PR body:
   - stage-1 POs, $, expedite / at-risk counts
   - on the 15th, the counts of `changes.csv` by `change_type` and `locked_reconciliation.csv` by `status`
   - the top 10 POs by $ due in the next 7 days
   - data-quality counts by issue
8. Merging the PR publishes the plan. Apps read `data/plans/latest.json` on `main`.
