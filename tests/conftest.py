"""Isolated schemas in a dedicated local PostgreSQL test database."""

import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo


@pytest.fixture
def pg_dsn():
    base = os.environ.get("CARDIO_TEST_POSTGRES_DSN")
    if not base:
        pytest.skip("Set CARDIO_TEST_POSTGRES_DSN to run real PostgreSQL tests")
    schema = "test_" + uuid4().hex
    with psycopg.connect(base, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            yield make_conninfo(base, options=f"-c search_path={schema}")
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture(params=["sqlite", "postgres"])
def make_store(request, tmp_path):
    from cardiovision.postgres import PostgresStore
    from cardiovision.store import Store

    if request.param == "postgres":
        dsn = request.getfixturevalue("pg_dsn")

        def create(**limits):
            store = PostgresStore(dsn, **limits)
            store.migrate()
            return store

        return create
    return lambda **limits: Store(tmp_path / "state.db", **limits)
