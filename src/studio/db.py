"""SQLite storage. One short-lived connection per call keeps it safe across worker threads."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from . import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, task TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL DEFAULT '', rubric TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL, source TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS examples (
    id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    prompt TEXT NOT NULL, response TEXT, split TEXT, grp TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS examples_dataset ON examples(dataset_id);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    dataset_id TEXT NOT NULL REFERENCES datasets(id), parent_id TEXT REFERENCES runs(id),
    name TEXT NOT NULL, method TEXT NOT NULL, base_model TEXT NOT NULL,
    params TEXT NOT NULL, compute TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS outputs (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    example_id INTEGER NOT NULL REFERENCES examples(id) ON DELETE CASCADE,
    which TEXT NOT NULL, text TEXT NOT NULL, cut_off INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, example_id, which)
);
CREATE TABLE IF NOT EXISTS judgments (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    example_id INTEGER NOT NULL REFERENCES examples(id) ON DELETE CASCADE,
    opponent TEXT NOT NULL, winner TEXT NOT NULL, scores TEXT NOT NULL,
    reason TEXT NOT NULL, judge TEXT NOT NULL,
    PRIMARY KEY (run_id, example_id, opponent)
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, project_id TEXT, kind TEXT NOT NULL, ref_id TEXT,
    status TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', done INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0, error TEXT, handle TEXT NOT NULL DEFAULT '{}',
    created REAL NOT NULL, started REAL, finished REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ts REAL NOT NULL, type TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, id);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

JSON_COLUMNS = {"rubric", "meta", "prompt", "params", "compute", "scores", "handle", "data", "value"}


@contextmanager
def connect():
    con = sqlite3.connect(paths.home() / "studio.db", timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def init():
    with connect() as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)


def _encode(values):
    return {k: json.dumps(v) if k in JSON_COLUMNS else v for k, v in values.items()}


def _decode(row):
    return {k: json.loads(row[k]) if k in JSON_COLUMNS else row[k] for k in row.keys()}


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def all(sql, *args) -> list[dict]:
    with connect() as con:
        return [_decode(r) for r in con.execute(sql, args)]


def one(sql, *args) -> dict | None:
    with connect() as con:
        row = con.execute(sql, args).fetchone()
        return _decode(row) if row else None


def scalar(sql, *args):
    with connect() as con:
        row = con.execute(sql, args).fetchone()
        return row[0] if row else None


def execute(sql, *args):
    with connect() as con:
        return con.execute(sql, args).rowcount


def insert(table, **values):
    insert_many(table, [values])
    return values


def insert_many(table, rows, replace=False):
    if not rows:
        return
    cols = list(rows[0])
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    sql = f"{verb} INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    with connect() as con:
        con.executemany(sql, [[_encode(r)[c] for c in cols] for r in rows])


def update(table, id_, **values):
    sets = ", ".join(f"{k} = ?" for k in values)
    execute(f"UPDATE {table} SET {sets} WHERE id = ?", *_encode(values).values(), id_)


def add_event(job_id, type_, ts=None, **data):
    insert("events", job_id=job_id, ts=ts or time.time(), type=type_, data=data)


def get_setting(key, default=None):
    row = one("SELECT value FROM settings WHERE key = ?", key)
    return row["value"] if row else default


def set_setting(key, value):
    insert_many("settings", [{"key": key, "value": value}], replace=True)
