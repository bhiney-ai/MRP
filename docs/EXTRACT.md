# Extraction runbook

The engine reads only CSVs in `data/raw/<as_of>/`. This runbook fills that folder from
NetSuite (SuiteQL) and the Notion Vendor Hub, using the NetSuite and Notion MCP connectors.
A scheduled Claude session follows it on the 1st and 15th. A person can follow it too.

`<as_of>` is the run date (YYYY-MM-DD). All commands run from the repo root.

## How a result becomes a CSV

Each query result is a JSON object: NetSuite `{"data": [...], "pageIndex", "numberOfPages", ...}`,
Notion `{"results": [...]}`.

- **Large results** (most NetSuite pages): the tool says the output "has been saved to <path>".
  Ingest that path directly:
  `mrp ingest --as-of <as_of> --name <extract> <path>`
- **Small results** come back inline. Write the JSON object exactly as returned to
  `data/raw/<as_of>/_inbox/<extract>_p<page>.json` and ingest that file.
  Copy it verbatim and never retype or summarize rows. If the result is long, re-run the query
  with a smaller `pageSize` so it is saved to a file instead.

Ingest each page as it arrives. `mrp extract-status --as-of <as_of>` shows pages ingested vs expected.

## NetSuite paging

Pages are capped at 1000 rows. Call `ns_runCustomSuiteQL` with `pageSize: 1000` and
`pageIndex: 0`, read `numberOfPages`, then fetch `pageIndex` 1..numberOfPages-1 with the
**identical** `sqlQuery`. Ingest every page under the same `--name`.

If a query times out (60s), do not retry it blindly:
- for `demand_*`, regenerate the plan with `--months-per-demand-query 3` (or 2) and pull the new
  chunks. Delete `data/raw/<as_of>/_pages/demand_*` first so old chunk shapes don't mix.
- for anything else, retry once. If it times out again, record it as failed in the run summary.

## Step 1: location map inputs

```bash
mrp extract-plan --as-of <as_of> --step 1 --out data/raw/<as_of>/_plan_step1.json
```

Run both queries:
- `locations` (NetSuite, about 115 rows)
- `warehouses` (Notion SQL via `notion-query-data-sources` with `mode: "sql"` and
  `data_source_urls` = the collection URL in the query)

Ingest them as `locations` and `warehouses`.

## Step 2: everything else

```bash
mrp extract-plan --as-of <as_of> --step 2 --out data/raw/<as_of>/_plan_step2.json [--since <baseline_as_of>]
```

On a mid-month run, pass `--since` with the as_of of the plan from the 1st. That makes `recent_pos`
cover every PO created since that plan.

Run every extract in the file, ingesting each under its `name`. NetSuite ones are paged.
Notion ones (`hub_*`) are one SQL call each: pass the query and the collection URL it references
in `data_source_urls`. Typical sizes:

| extract | pages (approx.) |
|---|---|
| demand_1..4 | 10–16 each |
| po_receipts | ~19 |
| on_hand | ~10–20 |
| open_po_lines | ~11 |
| item_vendor_history | ~10 |
| items | ~16 |
| vendors_ns, classes | 1–2 |
| recent_pos | 1–5 |
| hub_vendors, hub_lanes, hub_items | 1 call each |

Finish with `mrp extract-status --as-of <as_of>`. Every row must say `complete = True`.
