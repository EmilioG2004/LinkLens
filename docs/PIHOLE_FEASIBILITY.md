# Edge feasibility · Pi-hole query access

[Issue #21](https://github.com/EmilioG2004/LinkLens/issues/21) · [Pilot decision record](decisions/0001-edge-mail-pilot.md) · [Threat model](THREAT_MODEL.md)

**Synthetic evidence and a host check.** The offline probe below uses generated records. A later authorized host inspection found no running Pi-hole service, Pi-hole container or DNS listener on the intended Pi. No query history was accessed. Installed settings, permissions, VPN client visibility and independent LAN coverage remain unverified. See the [deployment options and rollback plan](DEPLOYMENT_PLAN.md).

## Approved order for the home test

Try a short-lived, read-only SQLite reader on the resolver host first. It avoids an administrative API credential and keeps collection outside DNS resolution. Accept it only if the operator authorizes the local reader's scope, it can isolate consenting clients, and delayed observations meet the pilot's needs. Query filters alone cannot restrict what a process with file access can read. This choice sets the order of the tests. Live access and deployment remain pending.

If that access is too broad or too slow, evaluate a restricted local broker that returns only approved fields for approved clients. Keep Pi-hole credentials out of LinkLens. If neither source can enforce consent and preserve existing privacy exclusions, stay on fixtures. Continuous collection belongs to M3.

| Candidate | Documented interface | Privileges and limits to verify |
|---|---|---|
| [Query database](https://docs.pi-hole.net/database/query-database/#query-table) | The `queries` view exposes a local ID, arrival timestamp, domain, numeric query type and status, and client. | A separate OS identity needs read access to the database and applicable sidecars, with no write access to files or directory. The [write interval](https://docs.pi-hole.net/ftldns/configfile/#dbinterval) and retention affect freshness and catch-up. Respect API exclusions even when reading the view. |
| [Pi-hole API](https://docs.pi-hole.net/api/) | The [v6 query schema](https://github.com/pi-hole/FTL/blob/master/src/api/docs/content/specs/queries.yaml) includes ID, time, domain, type, nullable status and client fields. Verify filters and pagination against the installed `/api/docs`. | Check [session authentication](https://docs.pi-hole.net/api/auth/) and actual access scope. Disabling [application password configuration edits](https://docs.pi-hole.net/ftldns/configfile/#app_sudo) does not establish query-only access. Bound each request and reject missing or ambiguous clients. |

## Reproduce offline

Run from the repository root. The [probe](../data/pihole_probe.py) needs only the Python standard library. The [tests](../tests/test_pihole_probe.py) use pytest.

```bash
python -m data.pihole_probe
python -m pytest -q tests/test_pihole_probe.py
```

| Synthetic source | Path | Unique markers observed / expected | Extra lookups | Replayed rows | Maximum first visibility lag |
|---|---|---:|---:|---:|---:|
| SQLite view | LAN | 3 / 3 | 1 | 3 | 9 s |
| SQLite view | VPN | 3 / 3 | 0 | 3 | 6 s |
| API payloads | LAN | 3 / 3 | 1 | 3 | 1 s |
| API payloads | VPN | 3 / 3 | 0 | 3 | 1 s |

The clock is simulated. Database batches arrive at seconds 10 and 20. API payloads arrive one second after each event. Lag runs from event arrival to first observation, independently of DNS response time. These values exercise the accounting logic and cannot rank live performance.

- Repeating the same source ID counts as a replay. A fresh ID for a previously seen marker counts as an extra lookup. The unapproved client, unknown status and wrong query type contributed no observations.
- When both paths shared the LAN identity, both adapters rejected all three VPN markers. The distinct synthetic names allow this test to detect a mismatch. A shared identity cannot establish live consent. Suspend any ambiguous path.
- The SQLite reader uses `mode=ro` and connection-local `query_only`. A write attempted **only against a disposable test fixture** failed with `SQLITE_READONLY` even with the second guard disabled. The file bytes were unchanged. The fixture writer appended a new row while the reader was closed. Reopening recovered it. No DNS server participated in this test.

## Sanitized event schema

| Field | Type and handling |
|---|---|
| Client identity | Source-side consent check only. Drop before creating an observation. |
| Event key | Source-local integer, held briefly for replay detection within one source generation. |
| Arrival and observation times | Local numeric seconds for lag and gap checks. |
| Hostname | Transient string. Only this field may go to the dedicated hostname scorer. |
| Query type and resolver status | Source-specific codes mapped to fixed categories locally. This probe accepts completed cached A records only. |
| Storage | Only approved daily counts and latency histograms by source, version and outcome, expiring after 45 days. The probe prints aggregates and removes its temporary files. |

## Live checks still required

1. With permission, verify the installed version and effective [privacy level](https://docs.pi-hole.net/ftldns/privacylevels/), client and domain exclusions, database availability, write interval, retention and journal mode. Levels 1 and above hide domains, level 2 also hides clients and level 3 disables detailed logging. Do not lower privacy settings.
2. Verify filesystem permissions and [read-only WAL support](https://www.sqlite.org/wal.html#read_only_databases). Require readable existing sidecars for an active WAL database under a non-writable directory. Never mark a changing database immutable. Use short reads with a timeout to limit lock and checkpoint contention. Never test writes on the resolver.
3. From each approved LAN and VPN test client, issue three unique controlled lookups. Query only the matching markers in a bounded window. Compare counts, repeats, replays, lag and distinguishability. Stop the reader and verify DNS continues responding. Record only aggregate findings.
4. Reopen with a bounded overlap window and count duplicate IDs. The synthetic run retains its in-memory deduplication state across connection closes. A process restart loses that state. Database rotation, retention expiry, API cursor resets or a missed window can cause gaps. Report uncertain coverage and avoid claiming exact recovery.
