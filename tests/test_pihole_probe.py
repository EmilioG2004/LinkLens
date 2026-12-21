"""Synthetic Edge feasibility tests. AI assistance by OpenAI Codex."""

import json
import socket
import sqlite3
from contextlib import closing

import pytest

from data import pihole_probe as probe


def test_fixture_reader_rejects_writes_even_without_query_only(tmp_path):
    path = tmp_path / "fixture #1.db"
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("CREATE TABLE storage(id INTEGER)")
        writer.commit()
    before = path.read_bytes()
    with probe._reader(path) as reader:
        assert reader.execute("PRAGMA query_only").fetchone() == (1,)
        for mode in ("ON", "OFF"):
            # On this disposable fixture only, test the independent URI access boundary.
            reader.execute(f"PRAGMA query_only = {mode}")
            with pytest.raises(sqlite3.OperationalError) as denied:
                reader.execute("INSERT INTO storage VALUES (1)")
            assert denied.value.sqlite_errorcode == sqlite3.SQLITE_READONLY
    assert path.read_bytes() == before
    with pytest.raises(sqlite3.ProgrammingError):
        reader.execute("SELECT 1")


def test_missing_database_is_never_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError), probe._reader(path):
        pytest.fail("Opening a missing database should fail")
    assert not path.exists()


def test_hidden_clients_and_unresolved_queries_never_count():
    row = {
        "time": 1,
        "domain": probe.TARGETS["lan"][0],
        "type": "A",
        "status": "CACHE",
    }
    page = {
        "queries": [
            row,
            {**row, "client": None},
            {**row, "client": {}},
            {**row, "client": {"ip": probe.CLIENTS["lan"]}, "status": None},
        ]
    }
    assert probe._api_page(page, "lan", 2) == []


def test_offline_coverage_replays_repeats_and_consent(monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail("Fixture probe attempted network access")

    monkeypatch.setattr(socket, "socket", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    report = probe.run_probe()
    assert report["synthetic_only"] is True
    for source in ("database", "api"):
        for path, repeat, db_lag in (("lan", 1, 9), ("vpn", 0, 6)):
            assert report["distinct"][source][path] == {
                "expected": 3,
                "observed": 3,
                "missing": 0,
                "repeat_queries": repeat,
                "replayed_rows": 3,
                "max_first_lag_seconds": db_lag if source == "database" else 1,
            }
        assert report["masked_vpn"][source]["vpn"] == {
            "expected": 3,
            "observed": 0,
            "missing": 3,
            "repeat_queries": 0,
            "replayed_rows": 0,
            "max_first_lag_seconds": None,
        }
        assert report["masked_vpn"][source]["lan"] == report["distinct"][source]["lan"]
    serialized = json.dumps(report)
    for forbidden in ("nonparticipant", ".invalid", *probe.CLIENTS.values()):
        assert forbidden not in serialized
