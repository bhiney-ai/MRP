"""Turn saved MCP query results into the CSVs the engine reads.

A NetSuite SuiteQL page looks like {"data": [...], "pageIndex": 0, "numberOfPages": 19, ...}.
A Notion SQL result looks like {"results": [...], ...}. Either may arrive wrapped in an MCP
content list ([{"type": "text", "text": "<json>"}]). Each page is copied verbatim into
data/raw/<as_of>/_pages/<name>/ and the CSV is rebuilt from all pages every time, so
re-ingesting a page is harmless.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from mrp.config import RAW_DIR


def _unwrap(obj):
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "text" in obj[0]:
        return _unwrap(json.loads(obj[0]["text"]))
    if isinstance(obj, dict) and "text" in obj and isinstance(obj["text"], str) and obj.get("type") == "text":
        return _unwrap(json.loads(obj["text"]))
    return obj


def parse_result_file(path: Path) -> tuple[list[dict], dict]:
    obj = _unwrap(json.loads(Path(path).read_text()))
    if "error" in obj and not obj.get("data") and not obj.get("results"):
        raise ValueError(f"{path}: query returned an error: {obj['error']}")
    rows = obj.get("data")
    if rows is None:
        rows = obj.get("results", [])
    meta = {k: v for k, v in obj.items() if k not in ("data", "results", "queryExecuted")}
    return rows, meta


def ingest(as_of: str, name: str, files: list[Path]) -> Path:
    pages_dir = RAW_DIR / as_of / "_pages" / name
    pages_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        _, meta = parse_result_file(f)
        idx = meta.get("pageIndex", 0) or 0
        shutil.copyfile(f, pages_dir / f"page_{int(idx):04d}.json")
    return rebuild_csv(as_of, name)


def rebuild_csv(as_of: str, name: str) -> Path:
    pages_dir = RAW_DIR / as_of / "_pages" / name
    rows: list[dict] = []
    expected = None
    seen = []
    for p in sorted(pages_dir.glob("page_*.json")):
        r, meta = parse_result_file(p)
        rows.extend(r)
        seen.append(meta.get("pageIndex", 0))
        expected = meta.get("numberOfPages", expected)
    df = pd.DataFrame(rows)
    out = RAW_DIR / as_of / f"{name}.csv"
    df.to_csv(out, index=False)
    status = {"name": name, "rows": len(df), "pages_ingested": len(seen), "pages_expected": expected}
    (RAW_DIR / as_of / "_pages" / name / "_status.json").write_text(json.dumps(status))
    return out


def extract_status(as_of: str) -> pd.DataFrame:
    rows = []
    for s in sorted((RAW_DIR / as_of / "_pages").glob("*/_status.json")):
        rows.append(json.loads(s.read_text()))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["complete"] = df["pages_expected"].isna() | (df["pages_ingested"] >= df["pages_expected"].fillna(1))
    return df
