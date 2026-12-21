"""Offline Pi-hole feasibility experiment. Only generated fixtures are supported.

AI attribution: OpenAI Codex assisted with the synthetic probe and its tests.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

CLIENTS = {"lan": "fixture-a", "vpn": "fixture-b"}
TARGETS = {path: tuple(f"{path}-{i}.invalid" for i in range(3)) for path in CLIENTS}


class Query(NamedTuple):
    """Private fixture input using the query view's numeric A and cache codes."""

    id: int
    timestamp: int
    domain: str
    client: str
    type: int = 1
    status: int = 3


class Observation(NamedTuple):
    """Minimal local projection after matching the client, query type and status."""

    id: int
    timestamp: int
    domain: str
    observed_at: int


@contextmanager
def _reader(path: Path):
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as db:
        db.execute("PRAGMA query_only = ON")
        yield db


def _database_page(db: sqlite3.Connection, path: str, now: int) -> list[Observation]:
    # Only this fixture's completed A/cache events qualify. No client value leaves SQLite.
    rows = db.execute(
        """SELECT id, timestamp, domain
           FROM queries
           WHERE timestamp BETWEEN 0 AND ? AND client = ?
             AND domain IN (?, ?, ?) AND type = 1 AND status = 3
           ORDER BY id LIMIT 32""",
        (now, CLIENTS[path], *TARGETS[path]),
    )
    return [Observation(*row, now) for row in rows]


def _api_page(page: dict, path: str, now: int) -> list[Observation]:
    """Validate a simulated response locally even if the upstream filter was too broad."""
    return [
        Observation(row["id"], row["time"], row["domain"], now)
        for row in page["queries"]
        if isinstance(row.get("client"), dict)
        and row["client"].get("ip") == CLIENTS[path]
        and row["domain"] in TARGETS[path]
        and row["type"] == "A"
        and row.get("status") == "CACHE"
        and 0 <= row["time"] <= now
    ]


def _summary(observations: list[Observation], expected: int) -> dict:
    seen_ids = set()
    first_lags = {}
    for event in observations:
        if event.id in seen_ids:
            continue
        seen_ids.add(event.id)
        first_lags.setdefault(event.domain, event.observed_at - event.timestamp)
    return {
        "expected": expected,
        "observed": len(first_lags),
        "missing": expected - len(first_lags),
        "repeat_queries": len(seen_ids) - len(first_lags),
        "replayed_rows": len(observations) - len(seen_ids),
        "max_first_lag_seconds": max(first_lags.values(), default=None),
    }


def _fixture(mask_vpn: bool) -> list[Query]:
    rows = []
    for path, targets in TARGETS.items():
        client = CLIENTS["lan"] if mask_vpn and path == "vpn" else CLIENTS[path]
        for target in targets:
            number = len(rows) + 1
            rows.append(Query(number, number, target, client))
    rows.extend(
        [
            Query(7, 7, TARGETS["lan"][0], "nonparticipant"),
            Query(8, 8, TARGETS["lan"][1], CLIENTS["lan"], status=0),
            Query(9, 9, TARGETS["lan"][2], CLIENTS["lan"], type=2),
            Query(10, 11, TARGETS["lan"][0], CLIENTS["lan"]),  # Fresh ID after reader exit
        ]
    )
    return rows


def _scenario(mask_vpn: bool) -> dict:
    rows = _fixture(mask_vpn)
    db_events = {path: [] for path in CLIENTS}
    api_events = {path: [] for path in CLIENTS}
    with TemporaryDirectory() as directory:
        file = Path(directory) / "fixture.db"
        with closing(sqlite3.connect(file)) as writer:
            writer.execute("CREATE TABLE storage(id, timestamp, domain, client, type, status)")
            writer.execute("CREATE VIEW queries AS SELECT * FROM storage")
            for start, stop in ((0, 10), (10, 20)):
                # The fixture writer appends a new lookup while the reader is closed.
                writer.executemany(
                    "INSERT INTO storage VALUES (?, ?, ?, ?, ?, ?)",
                    [r for r in rows if start < r.timestamp <= stop],
                )
                writer.commit()
                with _reader(file) as db:
                    for path in CLIENTS:
                        db_events[path].extend(_database_page(db, path, stop))

    # Simulate one second to API visibility and an overlapping page after the first batch.
    for arrival in rows:
        now = arrival.timestamp + 1
        payload = rows if arrival == rows[-1] else [arrival]
        page = {
            "queries": [
                {
                    "id": r.id,
                    "time": r.timestamp,
                    "domain": r.domain,
                    "type": "A" if r.type == 1 else "AAAA",
                    "status": "CACHE" if r.status == 3 else None,
                    "client": {"ip": r.client},
                }
                for r in payload
            ]
        }
        for path in CLIENTS:
            api_events[path].extend(_api_page(page, path, now))

    return {
        source: {path: _summary(events[path], len(TARGETS[path])) for path in CLIENTS}
        for source, events in (("database", db_events), ("api", api_events))
    }


def run_probe() -> dict:
    return {"synthetic_only": True, "distinct": _scenario(False), "masked_vpn": _scenario(True)}


if __name__ == "__main__":
    print(json.dumps(run_probe(), indent=2))
