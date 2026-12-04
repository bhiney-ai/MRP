"""Write a plan to data/plans/<as_of>/ as CSV + Parquet with a manifest, and update latest.json."""
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from mrp.config import PLANS_DIR, REPO_ROOT


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, tuple, set))).any():
            df[c] = df[c].map(lambda v: "|".join(map(str, v)) if isinstance(v, (list, tuple, set)) else v)
    return df


def write_plan(as_of: date, tables: dict[str, pd.DataFrame], manifest: dict, plans_dir: Path | None = None) -> Path:
    plans_dir = plans_dir or PLANS_DIR
    out = plans_dir / as_of.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, df in tables.items():
        df = _clean(df)
        df.to_csv(out / f"{name}.csv", index=False)
        df.to_parquet(out / f"{name}.parquet", index=False)
        files[name] = {"rows": len(df), "csv": f"{name}.csv", "parquet": f"{name}.parquet", "columns": list(df.columns)}
    manifest = {
        **manifest,
        "as_of": as_of.isoformat(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (plans_dir / "latest.json").write_text(json.dumps(
        {"as_of": as_of.isoformat(), "mode": manifest.get("mode"), "path": f"data/plans/{as_of.isoformat()}"}, indent=1))
    return out
