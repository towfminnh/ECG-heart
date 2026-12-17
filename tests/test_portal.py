from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from cardiovision.api import create_app
from cardiovision.postgres import PostgresStore
from test_api import RuntimeBoundary

PASSWORD = "local-test-password"


@dataclass
class Portal:
    app: object
    mail: list
    store: PostgresStore
    now: list

    def client(self):
        return TestClient(self.app)


@pytest.fixture
def portal(pg_dsn):
    store = PostgresStore(pg_dsn, minute_limit=5, daily_limit=7)
    store.migrate()
    mail = []
    now = [1_800_000_001]
    app = create_app(store=store, clock=lambda: now[0], model_loader=RuntimeBoundary,
                     mailer=lambda *message: mail.append(message))
    with TestClient(app):
        yield Portal(app, mail, store, now)


def post(client, action, **body):
    return client.post(f"/portal/{action}", json=body)


def login(client, email, password=PASSWORD):
    response = post(client, "login", email=email, password=password)
    assert response.status_code == 200, response.json()
    return response.json()


def verified(client, portal, email):
    assert post(client, "register", email=email, password=PASSWORD).status_code == 202
    recipient, purpose, token, _language = portal.mail[-1]
    assert (recipient, purpose) == (email, "verify")
    assert post(client, "verify", token=token).status_code == 204
    return login(client, email)


def headers(state, *, scoped=True):
    result = {"X-CSRF-Token": state["csrf_token"]}
    if scoped:
        result["X-Organization"] = state["active_organization"]["id"]
    return result


def organization(client, name, state):
    response = client.post("/portal/organizations", json={"name": name}, headers=headers(state, scoped=False))
    assert response.status_code == 201, response.json()
    return response.json()


def test_account_verification_and_session_lifecycle(portal):
    with portal.client() as owner:
        email = "owner@example.test"
        assert post(owner, "register", email=" Owner@Example.Test ", password=PASSWORD).status_code == 202
        original = portal.mail[-1][2]
        assert post(owner, "register", email=email, password="another-test-password").status_code == 202
        assert len(portal.mail) == 1
        state = login(owner, email)
        assert not state["verified"]
        denied = owner.post("/portal/organizations", json={"name": "A"}, headers=headers(state, scoped=False))
        assert denied.status_code == 403
        assert post(owner, "verification/resend", email=email).status_code == 202
        assert post(owner, "verify", token=original).status_code == 422
        assert post(owner, "verify", token=portal.mail[-1][2]).status_code == 204
        assert post(owner, "verify", token=portal.mail[-1][2]).status_code == 422
        state = owner.get("/portal/session").json()
        assert state["verified"]
        assert owner.post("/portal/logout", json={}).status_code == 403
        assert owner.post("/portal/logout", json={}, headers=headers(state, scoped=False)).status_code == 204
        assert owner.get("/portal/session").status_code == 401


def invite(owner, state, email):
    response = owner.post("/portal/invitations", headers=headers(state), json={"email": email, "language": "en"})
    assert response.status_code == 201, response.json()
    return response.json()["id"]


def test_owner_invitation_context_and_removal(portal):
    with portal.client() as owner, portal.client() as member:
        owner_state = organization(owner, "A", verified(owner, portal, "owner@example.test"))
        id_a = owner_state["active_organization"]["id"]
        member_state = verified(member, portal, "member@example.test")
        first = invite(owner, owner_state, "member@example.test")
        old_token = portal.mail[-1][2]
        assert owner.delete(f"/portal/invitations/{first}", headers=headers(owner_state)).status_code == 204
        invite(owner, owner_state, "member@example.test")
        token = portal.mail[-1][2]
        for actor, state, link, status in [
            (owner, owner_state, token, 422), (member, member_state, old_token, 422),
            (member, member_state, token, 200), (member, member_state, token, 403),
        ]:
            response = actor.post("/portal/invitations/accept", json={"token": link}, headers=headers(state, scoped=False))
            assert response.status_code == status, response.json()
            if status == 200:
                joined = response.json()
        assert joined["active_organization"] == {"id": id_a, "name": "A", "role": "Member"}
        assert member.get("/portal/members", headers=headers(joined)).status_code == 403
        other = organization(owner, "B", owner_state)
        assert owner.get("/portal/members", headers=headers(owner_state)).status_code == 409
        selected = owner.post("/portal/organizations/select", json={"organization_id": id_a},
                              headers=headers(other, scoped=False))
        assert selected.status_code == 200
        owner_state = selected.json()
        rows = owner.get("/portal/members", headers=headers(owner_state)).json()
        by_role = {row["role"]: row["id"] for row in rows}
        assert owner.delete(f"/portal/members/{by_role['Owner']}", headers=headers(owner_state)).status_code == 404
        assert owner.delete(f"/portal/members/{by_role['Member']}", headers=headers(owner_state)).status_code == 204
        assert member.get("/portal/members", headers=headers(joined)).status_code == 401
        assert member.get("/portal/session").status_code == 401


def test_reset_revokes_sessions_and_auth_is_throttled(portal):
    with portal.client() as client, portal.client() as second:
        email = "owner@example.test"
        verified(client, portal, email)
        login(second, email)
        assert post(client, "password/forgot", email=email).status_code == 202
        token = portal.mail[-1][2]
        new_password = "another-test-password"
        assert post(client, "password/reset", token=token, password=new_password).status_code == 204
        assert post(client, "password/reset", token=token, password=new_password).status_code == 422
        assert client.get("/portal/session").status_code == second.get("/portal/session").status_code == 401
        for _ in range(3):
            assert post(client, "login", email=email, password=PASSWORD).status_code == 401
        limited = post(client, "login", email=email, password=new_password)
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) > 0
        portal.now[0] += 300
        assert login(client, email, new_password)["verified"]


def test_portal_predictions_share_quota_and_keep_failures_transient(portal, caplog):
    with portal.client() as client:
        assert client.post("/demo/prediction").status_code == 200
        state = organization(client, "A", verified(client, portal, "owner@example.test"))
        auth = headers(state)
        assert client.post("/demo/prediction").status_code == 403
        assert client.post("/portal/predictions/sample", headers=auth, json={}).status_code == 422
        assert client.post("/portal/predictions/sample").status_code == 403
        sample = client.get("/demo/sample.json").json()
        assert client.post("/portal/predictions", headers=auth, json={**sample, "identifier": "marker-private"}).status_code == 422
        assert client.post("/portal/predictions", headers=auth, content=b" " * (512 * 1024 + 1)).status_code == 413
        assert client.get("/portal/usage", headers=auth).json()["reserved_requests"] == 0
        first = client.post("/portal/predictions/sample", headers=auth)
        second = client.post("/portal/predictions", headers=auth, json=sample)
        assert first.status_code == second.status_code == 200
        assert first.headers["Cache-Control"] == "no-store"
        assert first.json()["scores"] == second.json()["scores"]
        portal.app.state.model.fail = True
        try:
            assert client.post("/portal/predictions", headers=auth, json=sample).status_code == 503
        finally:
            portal.app.state.model.fail = False
        usage = client.get("/portal/usage", headers=auth).json()
        assert (usage["reserved_requests"], usage["successful_requests"]) == (3, 2)
        assert "marker-private" not in caplog.text
        assert "private details" not in caplog.text


@pytest.mark.parametrize("key_source", ["cli", "workspace"])
def test_mixed_web_and_api_one_slot_with_tenant_isolation(portal, key_source):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from test_api import bearer

    with portal.client() as client, portal.client() as outsider:
        auth = headers(organization(client, "A", verified(client, portal, "owner@example.test")))
        second = headers(organization(outsider, "B", verified(outsider, portal, "second@example.test")))
        if key_source == "cli":
            app_id = portal.store.create_application(auth["X-Organization"], "CLI scenario")
            _, key = portal.store.issue_key(app_id, ("predictions:write", "usage:read"))
        else:
            app_id = client.get("/portal/keys", headers=auth).json()["applications"][0]["id"]
            response = client.post("/portal/keys", headers=auth,
                                   json={"application_id": app_id, "scopes": ["predictions:write", "usage:read"]})
            assert response.status_code == 201, response.json()
            key = response.json()["api_key"]
        wave = client.get("/demo/sample.json").json()
        for _ in range(4):
            assert client.post("/portal/predictions/sample", headers=auth).status_code == 200
        barrier = Barrier(2)

        def run(path, request_headers, **kwargs):
            barrier.wait(timeout=5)
            return client.post(path, headers=request_headers, **kwargs)

        with ThreadPoolExecutor(max_workers=2) as executor:
            web = executor.submit(run, "/portal/predictions/sample", auth)
            api = executor.submit(run, "/v1/predictions", bearer(key), json=wave)
            calls = [web.result(timeout=10), api.result(timeout=10)]
        assert sorted(response.status_code for response in calls) == [200, 429]
        assert next(r for r in calls if r.status_code == 429).headers["Retry-After"] == "59"
        web_usage = client.get("/portal/usage", headers=auth).json()
        assert web_usage["successful_requests"] == web_usage["reserved_requests"] == 5
        assert web_usage == client.get("/v1/usage", headers=bearer(key)).json()
        assert outsider.get("/portal/usage", headers=second).json()["reserved_requests"] == 0
        assert outsider.post("/portal/predictions/sample", headers=second).status_code == 200


def test_key_issuance_scope_isolation_and_revocation(portal):
    from test_api import bearer

    with portal.client() as owner, portal.client() as other, portal.client() as member:
        state = organization(owner, "A", verified(owner, portal, "a@example.test"))
        auth = headers(state)
        b = headers(organization(other, "B", verified(other, portal, "b@example.test")))
        apps = owner.get("/portal/keys", headers=auth).json()["applications"]
        spec = {"application_id": apps[0]["id"], "scopes": ["usage:read"]}
        assert other.post("/portal/keys", headers=b, json=spec).status_code == 404
        response = owner.post("/portal/keys", headers=auth, json=spec)
        assert response.status_code == 201
        assert response.headers["Cache-Control"] == "no-store"
        issued = response.json()
        secret = issued["api_key"]
        assert secret not in owner.get("/portal/keys", headers=auth).text
        assert other.delete(f"/portal/keys/{issued['id']}", headers=b).status_code == 404
        m = verified(member, portal, "m@example.test")
        invite(owner, state, "m@example.test")
        joined = member.post("/portal/invitations/accept", headers=headers(m, scoped=False),
                             json={"token": portal.mail[-1][2]}).json()
        member_auth = headers(joined)
        assert member.get("/portal/keys", headers=member_auth).status_code == 403
        assert member.post("/portal/keys", headers=member_auth, json=spec).status_code == 403
        assert member.delete(f"/portal/keys/{issued['id']}", headers=member_auth).status_code == 403
        assert member.get("/portal/usage", headers=member_auth).status_code == 200
        assert member.post("/portal/predictions/sample", headers=member_auth).status_code == 200
        assert owner.post("/v1/predictions", headers=bearer(secret), json={}).status_code == 403
        assert owner.get("/v1/usage", headers=bearer(secret)).json()["reserved_requests"] == 1
        assert owner.delete(f"/portal/keys/{issued['id']}", headers=auth).status_code == 204
        assert owner.get("/v1/usage", headers=bearer(secret)).status_code == 401


def test_expiry_purpose_and_cross_origin_checks(portal):
    with portal.client() as client:
        email = "expiry@example.test"
        data = {"email": email, "password": PASSWORD}
        response = client.post("/portal/register", headers={"Origin": "https://other.example"}, json=data)
        assert response.status_code == 403
        assert portal.mail == []
        assert post(client, "register", **data).status_code == 202
        token = portal.mail[-1][2]
        assert post(client, "password/reset", token=token, password=PASSWORD).status_code == 422
        portal.now[0] += 3600
        assert post(client, "verify", token=token).status_code == 422
        assert post(client, "verification/resend", email=email).status_code == 202
        assert post(client, "verify", token=portal.mail[-1][2]).status_code == 204
        state = login(client, email)
        response = client.post("/portal/organizations", json={"name": "A"},
                               headers={**headers(state, scoped=False), "Origin": "null"})
        assert response.status_code == 403
        portal.now[0] += 8 * 3600
        assert client.get("/portal/session").status_code == 401


def test_invitation_concurrent_accept_and_expiry(portal):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    with portal.client() as owner, portal.client() as a, portal.client() as b:
        state = organization(owner, "A", verified(owner, portal, "owner@example.test"))
        first = verified(a, portal, "member@example.test")
        second = login(b, "member@example.test")
        invite(owner, state, "member@example.test")
        expired = portal.mail[-1][2]
        portal.now[0] += 86400
        state = login(owner, "owner@example.test")
        first = login(a, "member@example.test")
        second = login(b, "member@example.test")
        link = {"token": expired}
        assert a.post("/portal/invitations/accept", headers=headers(first, scoped=False), json=link).status_code == 422
        invite(owner, state, "member@example.test")
        link = {"token": portal.mail[-1][2]}
        barrier = Barrier(2)

        def accept(client, session):
            barrier.wait(timeout=5)
            return client.post("/portal/invitations/accept", headers=headers(session, scoped=False), json=link)

        with ThreadPoolExecutor(max_workers=2) as executor:
            one, two = executor.submit(accept, a, first), executor.submit(accept, b, second)
            assert sorted([one.result().status_code, two.result().status_code]) == [200, 422]
        assert [r["role"] for r in owner.get("/portal/members", headers=headers(state)).json()] == ["Member", "Owner"]


def test_portal_persistence_keeps_only_approved_metadata(portal, caplog):
    with portal.client() as client:
        state = organization(client, "Privacy", verified(client, portal, "privacy@example.test"))
        auth = headers(state)
        application = client.get("/portal/keys", headers=auth).json()["applications"][0]["id"]
        issued = client.post("/portal/keys", headers=auth, json={
            "application_id": application, "scopes": ["predictions:write"],
        }).json()
        assert issued["api_key"] and issued["id"]
        waveform = client.get("/demo/sample.json").json()
        waveform["samples"][0][0] = 0.109384702
        assert client.post("/portal/predictions", headers=auth, json=waveform).status_code == 200
        assert client.post("/portal/predictions", headers=auth, json={**waveform, "filename": "privacy-marker.json"}).status_code == 422
        with portal.store.connect() as conn:
            rows = [
                conn.execute(f"SELECT row_to_json(record) FROM {table} record").fetchall()
                for table in ("users", "sessions", "email_tokens", "api_keys", "reservations", "request_events", "counters")
            ]
        evidence = repr(rows) + caplog.text
        for marker in (PASSWORD, "0.109384702", "privacy-marker.json", issued["api_key"],
                       portal.mail[-1][2], state["csrf_token"], client.cookies["tdm_session"]):
            assert marker not in evidence
        assert set(rows[5][0][0]) == {"request_id", "tenant", "timestamp", "outcome", "duration_ms", "model_version"}


def test_postgres_backup_restores_membership_revocation_and_usage(portal):
    import os
    import subprocess
    from uuid import uuid4

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    from test_api import bearer

    container = os.environ.get("CARDIO_TEST_PG_CONTAINER")
    if not container:
        pytest.skip("Set CARDIO_TEST_PG_CONTAINER to run pg_dump and pg_restore in the test server")

    owner_email, member_email = "backup-owner@example.test", "backup-member@example.test"
    with portal.client() as owner, portal.client() as member:
        owner_state = organization(owner, "Restore team", verified(owner, portal, owner_email))
        member_state = verified(member, portal, member_email)
        invite(owner, owner_state, member_email)
        joined = member.post("/portal/invitations/accept", headers=headers(member_state, scoped=False),
                             json={"token": portal.mail[-1][2]})
        assert joined.status_code == 200
        assert member.post("/portal/predictions/sample", headers=headers(joined.json())).status_code == 200
        auth = headers(owner_state)
        application = owner.get("/portal/keys", headers=auth).json()["applications"][0]["id"]

        def issue():
            response = owner.post("/portal/keys", headers=auth, json={
                "application_id": application, "scopes": ["usage:read"],
            })
            assert response.status_code == 201
            return response.json()

        live, revoked = issue(), issue()
        assert owner.delete(f"/portal/keys/{revoked['id']}", headers=auth).status_code == 204

    with portal.store.connect() as source:
        database, schema, user = source.execute("SELECT current_database(), current_schema(), current_user").fetchone()
    assert schema.startswith("test_")
    target = "tdm_restore_" + uuid4().hex

    def pg_tool(*arguments, data=None):
        run = subprocess.run(["docker", "exec", "-i", container, *arguments],
                             input=data, capture_output=True, timeout=20)
        assert run.returncode == 0, f"{arguments[0]} failed"
        return run.stdout

    archive = pg_tool("pg_dump", "-U", user, "-d", database, "-n", schema, "-Fc", "--no-owner", "--no-acl")
    assert archive.startswith(b"PGDMP")
    with psycopg.connect(portal.store.dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target)))
        try:
            pg_tool("pg_restore", "-U", user, "-d", target, "--exit-on-error", "--no-owner", "--no-acl", data=archive)
            restored = PostgresStore(make_conninfo(portal.store.dsn, dbname=target), minute_limit=5, daily_limit=7)
            app = create_app(store=restored, clock=lambda: portal.now[0], model_loader=RuntimeBoundary)
            with TestClient(app) as client:
                assert client.get("/health/ready").status_code == 200
                restored_member = login(client, member_email)
                assert restored_member["active_organization"] == {
                    **owner_state["active_organization"], "role": "Member",
                }
                auth = headers(restored_member)
                usage = client.get("/portal/usage", headers=auth).json()
                assert (usage["reserved_requests"], usage["successful_requests"]) == (1, 1)
                assert client.get("/portal/keys", headers=auth).status_code == 403
                assert client.get("/v1/usage", headers=bearer(live["api_key"])).json() == usage
                assert client.get("/v1/usage", headers=bearer(revoked["api_key"])).status_code == 401
            with TestClient(create_app(store=restored, clock=lambda: portal.now[0], model_loader=RuntimeBoundary)) as client:
                assert login(client, owner_email)["active_organization"] == owner_state["active_organization"]
                assert client.get("/v1/usage", headers=bearer(live["api_key"])).json() == usage
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(target)))
