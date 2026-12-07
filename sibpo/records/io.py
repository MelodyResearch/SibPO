"""Reading and writing record tables.

Layout written by the pipeline (sharded, so parallel jobs never touch the same file)::

    $SIBPO_OUT/records/<table>/<shard>.csv      e.g. records/pisabench_generations/PB0139.csv

A directory with one flat file per table (``<root>/<table>.csv``) is read the same way,
so a released record package can be passed wherever a records root is expected.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

from .schema import TABLES

DTYPES = {  # columns that must stay strings (ids with leading zeros, mixed labels)
    "eval_id": str, "run_id": str, "frame_id": str, "video_id": str, "scene_id": str, "history_id": str,
    "item_id": str, "participant_id": str, "seed": str, "outcome": str, "policy": str, "task": str,
    "initial_frame_id": str, "input": str, "model": str, "method": str, "group_size": str,
    "checkpoint_update": str, "heldout_scenario": str, "training_run_id": str, "init_from": str,
}


def records_root() -> Path:
    return Path(os.environ.get("SIBPO_OUT", "outputs")) / "records"


def _safe(s) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", str(s))


class RecordWriter:
    """Writes rows of one table, one CSV per shard value, atomically."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else records_root()

    def path(self, table: str, shard) -> Path:
        return self.root / table / f"{_safe(shard)}.csv"

    def write(self, table: str, rows, shard=None, append: bool = False) -> list[Path]:
        spec = TABLES[table]
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        missing = [c for c in spec.columns if c not in df.columns]
        if missing:
            raise ValueError(f"{table}: missing columns {missing}")
        df = df[list(spec.columns)]
        groups = [(shard, df)] if shard is not None or spec.shard_by is None else list(df.groupby(spec.shard_by, sort=False))
        out = []
        for key, part in groups:
            p = self.path(table, key if key is not None else "all")
            p.parent.mkdir(parents=True, exist_ok=True)
            if append and p.exists():
                part.to_csv(p, mode="a", header=False, index=False)
            else:
                tmp = p.with_suffix(f".tmp{os.getpid()}")
                part.to_csv(tmp, index=False)
                os.replace(tmp, p)
            out.append(p)
        return out


def table_files(root: str | Path, table: str) -> list[Path]:
    root = Path(root)
    flat = root / f"{table}.csv"
    files = [flat] if flat.exists() else []
    d = root / table
    if d.is_dir():
        files += sorted(p for p in d.glob("*.csv"))
    return files


def load(table: str, *roots, required: bool = False, dedupe: bool = True) -> pd.DataFrame:
    """Concatenate a table from one or more records roots (later roots win on duplicate keys)."""
    spec = TABLES[table]
    roots = roots or (records_root(),)
    parts = []
    for r in roots:
        for f in table_files(r, table):
            df = pd.read_csv(f, dtype={c: t for c, t in DTYPES.items() if c in spec.columns}, keep_default_na=True)
            parts.append(df)
    if not parts:
        if required:
            raise FileNotFoundError(f"no records for table {table!r} under {[str(r) for r in roots]}")
        return pd.DataFrame(columns=list(spec.columns))
    df = pd.concat(parts, ignore_index=True)
    bad = [c for c in spec.columns if c not in df.columns]
    if bad:
        raise ValueError(f"{table}: columns {bad} missing in records")
    df = df[list(spec.columns)]
    if dedupe and spec.key:
        df = df.drop_duplicates(list(spec.key), keep="last")
    return df.reset_index(drop=True)


class Records:
    """Lazy, cached access to all tables under one or more roots."""

    def __init__(self, *roots):
        self.roots = [Path(r) for r in roots] or [records_root()]
        self._cache: dict[str, pd.DataFrame] = {}

    def __getitem__(self, table: str) -> pd.DataFrame:
        if table not in self._cache:
            self._cache[table] = load(table, *self.roots)
        return self._cache[table]

    def has(self, table: str) -> bool:
        return any(table_files(r, table) for r in self.roots)

    def evals(self) -> pd.DataFrame:
        return self["registry_evaluations"]
