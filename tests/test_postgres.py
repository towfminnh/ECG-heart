import os
import json
import subprocess
import sys

import psycopg
from fastapi.testclient import TestClient

from cardiovision.api import create_app
from cardiovision.store import configured_store
from test_api import RuntimeBoundary, bearer


def test_postgres_requires_migration_then_api_and_cli_share_persisted_state(pg_dsn, monkeypatch):
    monkeypatch.setenv("CARDIO_POSTGRES_DSN", pg_dsn)

    def admin(*args):
        run = subprocess.run([sys.executable, "-m", "cardiovision.admin", *args],
                             env=os.environ, capture_output=True, text=True, check=True)
        return json.loads(run.stdout)

    def app():
        return create_app(store=configured_store(), model_loader=RuntimeBoundary)

    with TestClient(app()) as client:
        assert client.get("/health/ready").status_code == 503
    admin("migrate")
    admin("migrate")
    tenant = admin("create-org", "Research")["organization_id"]
    application = admin("create-app", tenant, "Backend")["application_id"]
    issued = admin("issue-key", application, "--scope", "usage:read")
    headers = bearer(issued["api_key"])
    with TestClient(app()) as client:
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/usage", headers=headers).json()["reserved_requests"] == 0
    admin("revoke-key", issued["key_id"])
    with TestClient(app()) as client:
        assert client.get("/v1/usage", headers=headers).status_code == 401
        with psycopg.connect(pg_dsn) as conn:
            conn.execute("UPDATE schema_version SET version = 999")
        assert client.get("/health/ready").status_code == 503
        assert client.get("/v1/usage", headers=headers).status_code == 503


def test_upgrade_failure_rolls_back_then_prior_metadata_survives(pg_dsn):
    import pytest

    from cardiovision.postgres import MIGRATIONS, PostgresStore

    store = PostgresStore(pg_dsn)
    with psycopg.connect(pg_dsn) as conn:
        conn.execute("CREATE TABLE schema_version(version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO schema_version VALUES (1)")
        conn.execute(MIGRATIONS[0])
        conn.execute("INSERT INTO organizations VALUES ('known', 'Before upgrade')")
        # A schema collision forces version 2 to fail after earlier DDL statements.
        conn.execute("CREATE TABLE account_limits (unrelated TEXT)")
    assert not store.ready()
    with pytest.raises(psycopg.errors.DuplicateTable):
        store.migrate()
    with psycopg.connect(pg_dsn) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(1,)]
        assert conn.execute("SELECT to_regclass('users')").fetchone() == (None,)
        conn.execute("DROP TABLE account_limits")
    store.migrate()
    assert store.ready()
    assert store.usage("known", 61)["reserved_requests"] == 0
    store.reserve("known", lambda: 61)
    assert PostgresStore(pg_dsn).usage("known", 61)["reserved_requests"] == 1
