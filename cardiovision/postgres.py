"""PostgreSQL storage and explicit transactional migrations."""

from contextlib import closing

import psycopg

from cardiovision.store import ACCOUNTING_SCHEMA, Reservation, Store

MIGRATIONS = (
    ACCOUNTING_SCHEMA + """
    CREATE TABLE reservations (
        request_id TEXT PRIMARY KEY, tenant TEXT NOT NULL REFERENCES organizations(id),
        timestamp BIGINT NOT NULL
    );
    """,
    """
    CREATE TABLE users (
        id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
        verified BOOLEAN NOT NULL DEFAULT FALSE
    );
    CREATE TABLE memberships (
        tenant TEXT NOT NULL REFERENCES organizations(id),
        user_id TEXT NOT NULL REFERENCES users(id),
        role TEXT NOT NULL CHECK (role IN ('Owner', 'Member')),
        PRIMARY KEY (tenant, user_id)
    );
    CREATE TABLE sessions (
        digest TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
        tenant TEXT REFERENCES organizations(id), expires BIGINT NOT NULL
    );
    CREATE INDEX sessions_user ON sessions(user_id);
    CREATE TABLE email_tokens (
        digest TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
        purpose TEXT NOT NULL CHECK (purpose IN ('verify', 'reset')), expires BIGINT NOT NULL,
        UNIQUE (user_id, purpose)
    );
    CREATE TABLE invitations (
        id TEXT PRIMARY KEY, tenant TEXT NOT NULL REFERENCES organizations(id),
        email TEXT NOT NULL, digest TEXT UNIQUE NOT NULL, expires BIGINT NOT NULL,
        UNIQUE (tenant, email)
    );
    CREATE TABLE account_limits (
        subject TEXT PRIMARY KEY, bucket BIGINT NOT NULL, attempts INTEGER NOT NULL
    );
    """,
)
MIGRATION_LOCK = 414531309


class Connection(psycopg.Connection):
    def execute(self, query, params=None, **kwargs):
        # The shared accounting statements use SQLite's positional markers.
        if isinstance(query, str):
            query = query.replace("?", "%s")
        return super().execute(query, params, **kwargs)


class PostgresStore(Store):
    def __init__(self, dsn: str, *, minute_limit: int = 30, daily_limit: int = 300):
        if not dsn.strip() or min(minute_limit, daily_limit) < 1:
            raise ValueError("PostgreSQL connection and positive prediction limits are required")
        self.dsn = dsn
        self.minute_limit = minute_limit
        self.daily_limit = daily_limit

    def open(self):
        return Connection.connect(
            self.dsn, connect_timeout=3,
            **self._timeouts(),
        )

    def _timeouts(self):
        # Preserve connection options such as the isolated test schema.
        options = psycopg.conninfo.conninfo_to_dict(self.dsn).get("options", "")
        return {"options": f"{options} -c lock_timeout=2000 -c statement_timeout=5000"}

    def migrate(self):
        with self.open() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(?)", (MIGRATION_LOCK,))
            conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
            rows = conn.execute("SELECT version FROM schema_version").fetchall()
            version = rows[0][0] if rows else 0
            if len(rows) > 1 or not 0 <= version <= len(MIGRATIONS):
                raise psycopg.DatabaseError("Unsupported schema version")
            for migration in MIGRATIONS[version:]:
                conn.execute(migration)
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version VALUES (?)", (len(MIGRATIONS),))
            self.check_schema(conn)

    def check_schema(self, conn):
        rows = conn.execute("SELECT version FROM schema_version").fetchall()
        if rows != [(len(MIGRATIONS),)]:
            raise psycopg.DatabaseError("Unsupported schema version")
        conn.execute("""
            SELECT 1 FROM organizations, applications, api_keys, counters,
            request_events, reservations, users, memberships, sessions,
            email_tokens, invitations, account_limits WHERE FALSE
        """)

    def connect(self):
        from contextlib import suppress

        conn = self.open()
        try:
            self.check_schema(conn)
        except BaseException:
            with suppress(psycopg.Error):
                conn.close()
            raise
        return conn

    def initialize(self):
        with closing(self.connect()):
            pass

    def ready(self):
        try:
            self.initialize()
        except psycopg.Error:
            return False
        return True

    def lock_organization(self, conn, tenant: str):
        if conn.execute("SELECT id FROM organizations WHERE id = ? FOR UPDATE", (tenant,)).fetchone() is None:
            raise psycopg.IntegrityError("Unknown organization")

    def revoke_key(self, key_id: str) -> bool:
        with closing(self.connect()) as conn, conn:
            row = conn.execute(
                "SELECT a.tenant FROM api_keys k JOIN applications a ON k.app = a.id WHERE k.id = ?",
                (key_id,),
            ).fetchone()
            if row is None:
                return False
            self.lock_organization(conn, row[0])
            return conn.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,)).rowcount == 1

    def record_reservation(self, conn, reservation: Reservation):
        conn.execute(
            "INSERT INTO reservations VALUES (?, ?, ?)",
            (reservation.request_id, reservation.tenant, reservation.timestamp),
        )

    def check_reservation(self, conn, reservation: Reservation):
        if conn.execute(
            "SELECT 1 FROM reservations WHERE request_id = ? AND tenant = ? AND timestamp = ?",
            (reservation.request_id, reservation.tenant, reservation.timestamp),
        ).fetchone() is None:
            raise psycopg.IntegrityError("Unknown reservation")
