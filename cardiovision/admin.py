"""Local administration for organizations, applications and scoped keys."""

import argparse
import json
import sqlite3
from pathlib import Path

import psycopg

from cardiovision.postgres import PostgresStore
from cardiovision.store import SCOPES, configured_store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Explicitly select an SQLite file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create-org").add_argument("name")
    create_app = commands.add_parser("create-app")
    create_app.add_argument("organization_id")
    create_app.add_argument("name")
    issue = commands.add_parser("issue-key")
    issue.add_argument("application_id")
    issue.add_argument("--scope", choices=sorted(SCOPES), required=True, action="append")
    commands.add_parser("revoke-key").add_argument("key_id")
    commands.add_parser("migrate")
    args = parser.parse_args()
    try:
        store = configured_store(args.db)
        if args.command == "migrate":
            if isinstance(store, PostgresStore):
                store.migrate()
            else:
                store.initialize()
            print(json.dumps({"migrated": True}))
            return
        store.initialize()
        if args.command == "create-org":
            result = {"organization_id": store.create_organization(args.name)}
        elif args.command == "create-app":
            result = {"application_id": store.create_application(args.organization_id, args.name)}
        elif args.command == "issue-key":
            key_id, key = store.issue_key(args.application_id, tuple(args.scope))
            result = {"key_id": key_id, "api_key": key}
        else:
            if not store.revoke_key(args.key_id):
                parser.exit(1, "Key ID not found\n")
            result = {"revoked": True}
    except (sqlite3.IntegrityError, psycopg.IntegrityError):
        parser.exit(1, "Referenced organization or application does not exist\n")
    except (OSError, ValueError, sqlite3.Error, psycopg.Error):
        parser.exit(1, "Local administration database is unavailable\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
