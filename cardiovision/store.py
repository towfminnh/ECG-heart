"""SQLite tenancy, key lifecycle and atomic prediction accounting."""

import hashlib
import hmac
import os
import secrets
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

SCOPES = frozenset({"predictions:write", "usage:read"})
ACCOUNTING_SCHEMA = """
CREATE TABLE IF NOT EXISTS organizations (id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS applications (
    id TEXT PRIMARY KEY, tenant TEXT NOT NULL REFERENCES organizations(id), name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY, app TEXT NOT NULL REFERENCES applications(id), digest TEXT NOT NULL,
    scopes TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS counters (
    tenant TEXT NOT NULL REFERENCES organizations(id), window_seconds INTEGER NOT NULL,
    bucket INTEGER NOT NULL, reserved INTEGER NOT NULL DEFAULT 0,
    successful INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (tenant, window_seconds, bucket)
);
CREATE TABLE IF NOT EXISTS request_events (
    request_id TEXT PRIMARY KEY, tenant TEXT NOT NULL REFERENCES organizations(id),
    timestamp BIGINT NOT NULL, outcome TEXT NOT NULL, duration_ms INTEGER NOT NULL, model_version TEXT NOT NULL
);
"""
SCHEMA = f"""
BEGIN IMMEDIATE;
{ACCOUNTING_SCHEMA}
PRAGMA user_version = 1;
COMMIT;
"""


@dataclass(frozen=True)
class Principal:
    tenant: str
    scopes: frozenset[str]
    key_id: str


@dataclass(frozen=True)
class Reservation:
    tenant: str
    timestamp: int
    request_id: str


class QuotaExceeded(Exception):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after


class Store:
    def __init__(self, path: Path, *, minute_limit: int = 30, daily_limit: int = 300):
        if min(minute_limit, daily_limit) < 1:
            raise ValueError("Prediction limits must be positive")
        self.path = path.resolve()
        self.minute_limit = minute_limit
        self.daily_limit = daily_limit

    def connect(self, *, create: bool = False) -> sqlite3.Connection:
        mode = "rwc" if create else "rw"
        conn = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=2)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect(create=True)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                conn.executescript(SCHEMA)
            elif version != 1:
                raise sqlite3.DatabaseError("Unsupported schema version")
            self.check_schema(conn)

    @staticmethod
    def check_schema(conn: sqlite3.Connection) -> None:
        # Verify that the tables used by readiness-critical operations exist.
        conn.execute("SELECT count(*) FROM organizations, applications, api_keys, counters, request_events WHERE 0")

    def ready(self) -> bool:
        try:
            with closing(self.connect()) as conn:
                self.check_schema(conn)
                return conn.execute("PRAGMA user_version").fetchone()[0] == 1
        except sqlite3.Error:
            return False

    def create_organization(self, name: str) -> str:
        organization_id = uuid4().hex
        with closing(self.connect()) as conn, conn:
            conn.execute("INSERT INTO organizations VALUES (?, ?)", (organization_id, name))
        return organization_id

    def create_application(self, tenant: str, name: str) -> str:
        application_id = uuid4().hex
        with closing(self.connect()) as conn, conn:
            conn.execute("INSERT INTO applications VALUES (?, ?, ?)", (application_id, tenant, name))
        return application_id

    def issue_key(self, application: str, scopes: tuple[str, ...]) -> tuple[str, str]:
        with closing(self.connect()) as conn, conn:
            return self.insert_key(conn, application, scopes)

    @staticmethod
    def insert_key(conn, application: str, scopes: tuple[str, ...]) -> tuple[str, str]:
        if not scopes or not set(scopes) <= SCOPES:
            raise ValueError("Invalid key scope")
        key_id = uuid4().hex
        key = f"cv_{key_id}.{secrets.token_urlsafe(32)}"
        digest = hashlib.sha256(key.encode()).hexdigest()
        conn.execute(
            "INSERT INTO api_keys(id, app, digest, scopes) VALUES (?, ?, ?, ?)",
            (key_id, application, digest, " ".join(sorted(set(scopes)))),
        )
        return key_id, key

    def revoke_key(self, key_id: str) -> bool:
        with closing(self.connect()) as conn, conn:
            cursor = conn.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,))
            return cursor.rowcount == 1

    def authenticate(self, key: str) -> Principal | None:
        prefix, dot, secret = key.partition(".")
        if not prefix.startswith("cv_") or len(prefix) != 35 or not dot or len(secret) != 43:
            return None
        digest = hashlib.sha256(key.encode()).hexdigest()
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT a.tenant, k.digest, k.scopes FROM api_keys k JOIN applications a ON k.app = a.id "
                "WHERE k.id = ? AND k.revoked = 0",
                (prefix[3:],),
            ).fetchone()
        if row and hmac.compare_digest(row[1], digest):
            return Principal(row[0], frozenset(row[2].split()), prefix[3:])
        return None

    def lock_organization(self, conn, tenant: str) -> None:
        conn.execute("BEGIN IMMEDIATE")

    def record_reservation(self, conn, reservation: Reservation) -> None:
        pass

    def reserve(self, tenant: str, clock: Callable[[], float], request_id: str | None = None, *, authorize=None) -> Reservation:
        windows = ((60, self.minute_limit), (86400, self.daily_limit))
        with closing(self.connect()) as conn, conn:
            self.lock_organization(conn, tenant)
            if authorize is not None:
                authorize(conn)
            timestamp = int(clock())
            blocked = []
            for seconds, limit in windows:
                row = conn.execute(
                    "SELECT reserved FROM counters WHERE tenant = ? AND window_seconds = ? AND bucket = ?",
                    (tenant, seconds, timestamp // seconds),
                ).fetchone()
                if row and row[0] >= limit:
                    blocked.append(seconds - timestamp % seconds)
            if blocked:
                raise QuotaExceeded(max(blocked))
            for seconds, _ in windows:
                conn.execute(
                    "INSERT INTO counters(tenant, window_seconds, bucket, reserved) VALUES (?, ?, ?, 1) "
                    "ON CONFLICT(tenant, window_seconds, bucket) DO UPDATE SET reserved = counters.reserved + 1",
                    (tenant, seconds, timestamp // seconds),
                )
            reservation = Reservation(tenant, timestamp, request_id or uuid4().hex)
            self.record_reservation(conn, reservation)
        return reservation

    def finish(self, reservation: Reservation, outcome: str, duration_ms: int, model_version: str) -> None:
        with closing(self.connect()) as conn, conn:
            self.check_reservation(conn, reservation)
            event = conn.execute(
                "INSERT INTO request_events VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(request_id) DO NOTHING",
                (reservation.request_id, reservation.tenant, reservation.timestamp, outcome, duration_ms, model_version),
            )
            if event.rowcount == 1 and outcome == "success":
                conn.execute(
                    "UPDATE counters SET successful = successful + 1 "
                    "WHERE tenant = ? AND window_seconds = 86400 AND bucket = ?",
                    (reservation.tenant, reservation.timestamp // 86400),
                )

    def check_reservation(self, conn, reservation: Reservation) -> None:
        pass

    def usage(self, tenant: str, timestamp: int) -> dict:
        with closing(self.connect()) as conn:
            return self.read_usage(conn, tenant, timestamp)

    def read_usage(self, conn, tenant: str, timestamp: int) -> dict:
        row = conn.execute(
            "SELECT reserved, successful FROM counters WHERE tenant = ? AND window_seconds = 86400 AND bucket = ?",
            (tenant, timestamp // 86400),
        ).fetchone()
        reserved, successful = row or (0, 0)
        return {
            "utc_day": datetime.fromtimestamp(timestamp, UTC).date().isoformat(),
            "minute_limit": self.minute_limit,
            "daily_limit": self.daily_limit,
            "reserved_requests": reserved,
            "successful_requests": successful,
        }


def configured_store(path: Path | None = None, *, postgres_dsn: str | None = None, **limits) -> Store:
    if path is None:
        dsn = postgres_dsn if postgres_dsn is not None else os.environ.get("CARDIO_POSTGRES_DSN")
        if dsn is not None:
            from cardiovision.postgres import PostgresStore

            return PostgresStore(dsn, **limits)
    return Store(path if path is not None else Path(os.environ.get("CARDIO_DB", ".local/state.db")), **limits)
