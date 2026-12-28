"""SQLite record of runs and proposals. Holds hidden truth: never expose it to an agent."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .world import WORLD_VERSION

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    world_version TEXT NOT NULL,
    config TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals (
    run_id TEXT NOT NULL REFERENCES runs(id),
    seq INTEGER NOT NULL,           -- every proposal, including rejected ones
    experiment INTEGER,             -- budget slot; NULL when rejected
    created_at TEXT NOT NULL,
    formula TEXT NOT NULL,          -- as proposed
    composition TEXT,               -- canonical
    temperature REAL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'failed', 'rejected')),
    observed TEXT NOT NULL,         -- what the agent was told
    truth TEXT,                     -- what really happened
    method TEXT NOT NULL DEFAULT 'solid_state',
    PRIMARY KEY (run_id, seq),
    UNIQUE (run_id, experiment)
);
"""


class BudgetExhausted(RuntimeError):
    """All experiments of the run have been used."""


@dataclass(frozen=True)
class RunConfig:
    world_kind: str
    world_seed: int
    budget: int
    agent: str = ""  # method, or model name for LLM runs
    note: str = ""  # e.g. the prompt used
    noise_sd: float = 0.1  # log10 units
    failure_rate: float = 0.02
    t_min: float = 400.0
    t_max: float = 1200.0

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must be at least 1")
        if not 0 <= self.failure_rate < 1 or self.noise_sd < 0:
            raise ValueError("noise must be >= 0 and failure rate in [0, 1)")


@dataclass(frozen=True)
class Run:
    id: str
    created_at: str
    world_version: str
    config: RunConfig


@dataclass(frozen=True)
class Proposal:
    seq: int
    experiment: int | None
    created_at: str
    formula: str
    composition: str | None
    temperature: float | None
    reason: str
    status: str
    observed: dict[str, Any]
    truth: dict[str, Any] | None
    method: str = "solid_state"


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        # Tool calls may arrive on different threads; the lock serialises them.
        self._db = sqlite3.connect(path, timeout=30, check_same_thread=False, isolation_level=None)
        self._lock = threading.RLock()
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        columns = {r["name"] for r in self._db.execute("PRAGMA table_info(proposals)")}
        if "method" not in columns:  # records made before world version 0.2
            self._db.execute(
                "ALTER TABLE proposals ADD COLUMN method TEXT NOT NULL DEFAULT 'solid_state'"
            )

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def create_run(self, config: RunConfig) -> Run:
        run = Run(secrets.token_hex(4), _now(), WORLD_VERSION, config)
        with self._transaction():
            self._db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?)",
                (run.id, run.created_at, run.world_version, json.dumps(asdict(config))),
            )
        return run

    def run(self, run_id: str) -> Run:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"no such run: {run_id}")
        return _run(row)

    def runs(self) -> list[Run]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM runs ORDER BY created_at, rowid").fetchall()
        return [_run(r) for r in rows]

    def proposals(self, run_id: str) -> list[Proposal]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM proposals WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
        return [
            Proposal(
                **{k: r[k] for k in r.keys() if k not in ("run_id", "observed", "truth")},
                observed=json.loads(r["observed"]),
                truth=json.loads(r["truth"]) if r["truth"] else None,
            )
            for r in rows
        ]

    def count(self, run_id: str) -> int:
        """Number of proposals so far; changes whenever the run does."""
        with self._lock:
            query = "SELECT COUNT(*) FROM proposals WHERE run_id = ?"
            return self._db.execute(query, (run_id,)).fetchone()[0]

    def add(
        self,
        run: Run,
        *,
        formula: str,
        composition: str | None,
        temperature: float | None,
        reason: str,
        status: str,
        observed: dict[str, Any],
        truth: dict[str, Any] | None = None,
        method: str = "solid_state",
    ) -> int | None:
        """Record a proposal; returns its experiment number (None if rejected)."""
        with self._transaction():
            seq, used = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0), COUNT(experiment) FROM proposals WHERE run_id = ?",
                (run.id,),
            ).fetchone()
            experiment = None
            if status != "rejected":
                # Checked here so that no two callers can share the last slot.
                if used >= run.config.budget:
                    raise BudgetExhausted
                experiment = used + 1
            self._db.execute(
                "INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.id, seq + 1, experiment, _now(), formula, composition, temperature,
                    reason, status, json.dumps(observed), json.dumps(truth) if truth else None,
                    method,
                ),
            )  # fmt: skip
        return experiment


def _run(row: sqlite3.Row) -> Run:
    config = RunConfig(**json.loads(row["config"]))
    return Run(row["id"], row["created_at"], row["world_version"], config)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
