"""Session authentication and tenant-scoped workspace routes."""

import hashlib
import hmac
import logging
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cardiovision.api import APIError, bounded_body

COOKIE = "tdm_session"
SESSION_TTL = 8 * 3600
TOKEN_TTL = {"verify": 3600, "reset": 1800, "invite": 86400}
PASSWORDS = PasswordHasher()
DUMMY_HASH = PASSWORDS.hash(secrets.token_urlsafe(32))
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")
EMAIL_PATTERN = re.compile(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+")
LOGGER = logging.getLogger(__name__)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def new_secret():
    return secrets.token_urlsafe(32)


def csrf(secret):
    return digest("csrf:" + secret)


def deny_session():
    return APIError(401, "invalid_session", "Sign in to continue")


def deny_permission(code="permission_denied"):
    return APIError(403, code, "This action is unavailable for your account")


def absent():
    return APIError(404, "resource_not_found", "The resource is unavailable")


def invalid_link():
    return APIError(422, "invalid_link", "The link is invalid or expired")


def email_address(value):
    email = value.strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise APIError(422, "invalid_account_input", "Check the submitted fields")
    return email


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EmailInput(Input):
    email: Annotated[str, Field(max_length=320)]
    language: Literal["en", "vi"] = "vi"


class CredentialsInput(EmailInput):
    password: Annotated[str, Field(min_length=1, max_length=128)]


class LinkInput(Input):
    token: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]


class ResetInput(LinkInput):
    password: Annotated[str, Field(min_length=12, max_length=128)]


class NameInput(Input):
    name: Annotated[str, Field(min_length=1, max_length=100)]


class SelectInput(Input):
    organization_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class KeyInput(Input):
    application_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    scopes: Annotated[list[Literal["predictions:write", "usage:read"]], Field(min_length=1, max_length=2)]


def body(model):
    async def parse(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise APIError(415, "json_required", "Send an application/json request")
        try:
            return model.model_validate_json(await bounded_body(request))
        except ValidationError:
            raise APIError(422, "invalid_account_input", "Check the submitted fields") from None
    return Depends(parse)


def same_origin(request: Request):
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        raise deny_permission("invalid_csrf")


@dataclass(frozen=True)
class Session:
    secret: str
    user_id: str
    email: str
    verified: bool
    tenant: str | None
    role: str | None


class Portal:
    def __init__(self, store, clock, mailer):
        self.store = store
        self.clock = clock
        self.mailer = mailer

    def now(self):
        return int(self.clock())

    def send(self, address, purpose, token, language):
        try:
            self.mailer(address, purpose, token, language)
        except (OSError, ValueError):
            LOGGER.warning("Local account email delivery failed")

    def throttle(self, request: Request, action: str, email: str):
        bucket, elapsed = divmod(self.now(), 300)
        address = request.client.host if request.client else "unknown"
        with self.store.connect() as conn:
            subjects = [(digest(f"{action}:address:{address}"), 60), (digest(f"{action}:email:{email}"), 5)]
            for subject, _limit in subjects:
                conn.execute(
                    "INSERT INTO account_limits VALUES (?, ?, 1) "
                    "ON CONFLICT(subject) DO UPDATE SET bucket = excluded.bucket, "
                    "attempts = CASE WHEN account_limits.bucket = excluded.bucket "
                    "THEN least(account_limits.attempts + 1, 61) ELSE 1 END",
                    (subject, bucket),
                )
            attempts = [conn.execute("SELECT attempts FROM account_limits WHERE subject = ?", (subject,)).fetchone()[0]
                        for subject, _limit in subjects]
        if any(attempt > limit for attempt, (_subject, limit) in zip(attempts, subjects, strict=True)):
            raise APIError(429, "account_throttled", "Try again later", {"Retry-After": str(300 - elapsed)})

    def issue_email_token(self, conn, user_id, purpose):
        token = new_secret()
        conn.execute(
            "INSERT INTO email_tokens VALUES (?, ?, ?, ?) ON CONFLICT(user_id, purpose) "
            "DO UPDATE SET digest = excluded.digest, expires = excluded.expires",
            (digest(token), user_id, purpose, self.now() + TOKEN_TTL[purpose]),
        )
        return token

    def session(self, conn, request: Request) -> Session:
        secret = request.cookies.get(COOKIE, "")
        if not TOKEN_PATTERN.fullmatch(secret):
            raise deny_session()
        row = conn.execute(
            "SELECT u.id, u.email, u.verified, s.tenant, m.role "
            "FROM sessions s JOIN users u ON s.user_id = u.id "
            "LEFT JOIN memberships m ON m.user_id = s.user_id AND m.tenant = s.tenant "
            "WHERE s.digest = ? AND s.expires > ?",
            (digest(secret), self.now()),
        ).fetchone()
        if row is None:
            raise deny_session()
        if request.method not in {"GET", "HEAD"}:
            same_origin(request)
            supplied = request.headers.get("x-csrf-token", "")
            if not re.fullmatch(r"[a-f0-9]{64}", supplied) or not hmac.compare_digest(supplied, csrf(secret)):
                raise deny_permission("invalid_csrf")
        return Session(secret, *row)

    def workspace(self, conn, request: Request, *, owner=False) -> Session:
        state = self.session(conn, request)
        if not state.verified:
            raise deny_permission("verification_required")
        if state.tenant is None or state.role is None:
            raise deny_permission("organization_required")
        if request.headers.get("x-organization") != state.tenant:
            raise APIError(409, "stale_organization", "Reload the current organization")
        if owner and state.role != "Owner":
            raise deny_permission()
        return state

    @contextmanager
    def workspace_transaction(self, request, *, owner=False):
        with self.store.connect() as conn:
            state = self.workspace(conn, request, owner=owner)
            self.store.lock_organization(conn, state.tenant)
            current = self.workspace(conn, request, owner=owner)
            yield conn, current

    def state(self, conn, session):
        organizations = [
            {"id": row[0], "name": row[1], "role": row[2]} for row in conn.execute(
                "SELECT o.id, o.name, m.role FROM memberships m JOIN organizations o ON o.id = m.tenant "
                "WHERE m.user_id = ? ORDER BY o.name, o.id", (session.user_id,),
            )
        ]
        return {
            "email": session.email, "verified": session.verified,
            "csrf_token": csrf(session.secret),
            "organizations": organizations,
            "active_organization": next((org for org in organizations if org["id"] == session.tenant), None),
        }

    def rotate(self, conn, response, request, state, tenant):
        old = request.cookies.get(COOKIE, "")
        if TOKEN_PATTERN.fullmatch(old):
            conn.execute("DELETE FROM sessions WHERE digest = ?", (digest(old),))
        secret = new_secret()
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                     (digest(secret), state.user_id, tenant, self.now() + SESSION_TTL))
        response.set_cookie(COOKIE, secret, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https", max_age=SESSION_TTL)
        return self.state(conn, Session(secret, state.user_id, state.email, state.verified, tenant, None))

    def account_routes(self, router: APIRouter):
        @router.post("/register", status_code=202)
        def register(request: Request, data: CredentialsInput = body(CredentialsInput)):
            same_origin(request)
            email = email_address(data.email)
            if len(data.password) < 12:
                raise APIError(422, "invalid_account_input", "Use a password of at least 12 characters")
            self.throttle(request, "register", email)
            user_id = uuid4().hex
            password_hash = PASSWORDS.hash(data.password)
            with self.store.connect() as conn:
                created = conn.execute(
                    "INSERT INTO users(id, email, password_hash) VALUES (?, ?, ?) ON CONFLICT(email) DO NOTHING",
                    (user_id, email, password_hash),
                ).rowcount
                token = self.issue_email_token(conn, user_id, "verify") if created else None
            if token:
                self.send(email, "verify", token, data.language)
            return {"accepted": True}

        def send_token(request, data, purpose):
            same_origin(request)
            email = email_address(data.email)
            self.throttle(request, purpose, email)
            with self.store.connect() as conn:
                user = conn.execute("SELECT id, verified FROM users WHERE email = ? FOR UPDATE", (email,)).fetchone()
                token = self.issue_email_token(conn, user[0], purpose) if user and user[1] == (purpose == "reset") else None
            if token:
                self.send(email, purpose, token, data.language)
            return {"accepted": True}

        @router.post("/verification/resend", status_code=202)
        def resend(request: Request, data: EmailInput = body(EmailInput)):
            return send_token(request, data, "verify")

        @router.post("/password/forgot", status_code=202)
        def forgot(request: Request, data: EmailInput = body(EmailInput)):
            return send_token(request, data, "reset")

        def consume(request, data, purpose):
            same_origin(request)
            token_hash = digest(data.token)
            with self.store.connect() as conn:
                user = conn.execute(
                    "SELECT u.id FROM email_tokens t JOIN users u ON u.id = t.user_id "
                    "WHERE t.digest = ? AND t.purpose = ? FOR UPDATE OF u",
                    (token_hash, purpose),
                ).fetchone()
                if not user or not conn.execute(
                    "DELETE FROM email_tokens WHERE digest = ? AND purpose = ? AND expires > ? RETURNING user_id",
                    (token_hash, purpose, self.now()),
                ).fetchone():
                    raise invalid_link()
                if purpose == "verify":
                    conn.execute("UPDATE users SET verified = TRUE WHERE id = ?", (user[0],))
                else:
                    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (PASSWORDS.hash(data.password), user[0]))
                    conn.execute("DELETE FROM sessions WHERE user_id = ?", (user[0],))

        @router.post("/verify", status_code=204)
        def verify(request: Request, data: LinkInput = body(LinkInput)):
            consume(request, data, "verify")

        @router.post("/password/reset", status_code=204)
        def reset(request: Request, data: ResetInput = body(ResetInput)):
            consume(request, data, "reset")

        @router.post("/login")
        def login(request: Request, response: Response, data: CredentialsInput = body(CredentialsInput)):
            same_origin(request)
            email = email_address(data.email)
            self.throttle(request, "login", email)
            with self.store.connect() as conn:
                row = conn.execute(
                    "SELECT id, verified, password_hash FROM users WHERE email = ? FOR UPDATE", (email,),
                ).fetchone()
                try:
                    PASSWORDS.verify(row[2] if row else DUMMY_HASH, data.password)
                except VerifyMismatchError:
                    raise APIError(401, "invalid_credentials", "Check your email and password") from None
                if row is None:
                    raise APIError(401, "invalid_credentials", "Check your email and password")
                memberships = conn.execute(
                    "SELECT tenant FROM memberships WHERE user_id = ? LIMIT 2", (row[0],),
                ).fetchall() if row[1] else []
                tenant = memberships[0][0] if len(memberships) == 1 else None
                return self.rotate(conn, response, request, Session("", row[0], email, row[1], None, None), tenant)

        @router.get("/session")
        def inspect(request: Request):
            with self.store.connect() as conn:
                return self.state(conn, self.session(conn, request))

        @router.post("/logout", status_code=204)
        def logout(request: Request, response: Response):
            with self.store.connect() as conn:
                session = self.session(conn, request)
                conn.execute("SELECT id FROM users WHERE id = ? FOR UPDATE", (session.user_id,))
                session = self.session(conn, request)
                conn.execute("DELETE FROM sessions WHERE digest = ?", (digest(session.secret),))
            response.delete_cookie(COOKIE, httponly=True, samesite="lax", secure=request.url.scheme == "https")

    def verified_session(self, conn, request, *, lock_user=False):
        state = self.session(conn, request)
        if lock_user:
            conn.execute("SELECT id FROM users WHERE id = ? FOR UPDATE", (state.user_id,))
            state = self.session(conn, request)
        if not state.verified:
            raise deny_permission("verification_required")
        return state

    def organization_routes(self, router: APIRouter):
        @router.post("/organizations", status_code=201)
        def create(request: Request, response: Response, data: NameInput = body(NameInput)):
            name = data.name.strip()
            if not name or any(ord(char) < 32 for char in name):
                raise APIError(422, "invalid_account_input", "Enter an organization name")
            with self.store.connect() as conn:
                state = self.verified_session(conn, request, lock_user=True)
                tenant = uuid4().hex
                conn.execute("INSERT INTO organizations VALUES (?, ?)", (tenant, name))
                conn.execute("INSERT INTO memberships VALUES (?, ?, 'Owner')", (tenant, state.user_id))
                conn.execute("INSERT INTO applications VALUES (?, ?, 'Default')", (uuid4().hex, tenant))
                return self.rotate(conn, response, request, state, tenant)

        @router.post("/organizations/select")
        def select(request: Request, response: Response, data: SelectInput = body(SelectInput)):
            with self.store.connect() as conn:
                state = self.verified_session(conn, request, lock_user=True)
                if conn.execute(
                    "SELECT 1 FROM memberships WHERE tenant = ? AND user_id = ?",
                    (data.organization_id, state.user_id),
                ).fetchone() is None:
                    raise absent()
                self.store.lock_organization(conn, data.organization_id)
                if conn.execute(
                    "SELECT 1 FROM memberships WHERE tenant = ? AND user_id = ?",
                    (data.organization_id, state.user_id),
                ).fetchone() is None:
                    raise absent()
                return self.rotate(conn, response, request, state, data.organization_id)

        @router.get("/members")
        def members(request: Request):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                return [
                    {"id": row[0], "email": row[1], "role": row[2]}
                    for row in conn.execute(
                        "SELECT u.id, u.email, m.role FROM memberships m JOIN users u ON u.id = m.user_id "
                        "WHERE m.tenant = ? ORDER BY u.email", (state.tenant,),
                    )
                ]

        @router.delete("/members/{member_id}", status_code=204)
        def remove(request: Request, member_id: str):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                if conn.execute(
                    "DELETE FROM memberships WHERE tenant = ? AND user_id = ? AND role = 'Member'",
                    (state.tenant, member_id),
                ).rowcount != 1:
                    raise absent()
                conn.execute("DELETE FROM sessions WHERE user_id = ? AND tenant = ?", (member_id, state.tenant))

        @router.get("/invitations")
        def invitations(request: Request):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                return [
                    {"id": row[0], "email": row[1], "expires": row[2]}
                    for row in conn.execute(
                        "SELECT id, email, expires FROM invitations WHERE tenant = ? ORDER BY email", (state.tenant,),
                    )
                ]

        @router.post("/invitations", status_code=201)
        def invite(request: Request, data: EmailInput = body(EmailInput)):
            email = email_address(data.email)
            with self.workspace_transaction(request, owner=True) as (conn, state):
                if conn.execute(
                    "SELECT 1 FROM memberships m JOIN users u ON u.id = m.user_id WHERE tenant = ? AND email = ?",
                    (state.tenant, email),
                ).fetchone():
                    raise APIError(409, "already_member", "The account already belongs to this organization")
                invite_id, token = uuid4().hex, new_secret()
                expires = self.now() + TOKEN_TTL["invite"]
                conn.execute(
                    "INSERT INTO invitations VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(tenant, email) DO UPDATE SET "
                    "id = excluded.id, digest = excluded.digest, expires = excluded.expires",
                    (invite_id, state.tenant, email, digest(token), expires),
                )
            self.send(email, "invite", token, data.language)
            return {"id": invite_id, "email": email, "expires": expires}

        @router.delete("/invitations/{invite_id}", status_code=204)
        def cancel(request: Request, invite_id: str):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                if conn.execute(
                    "DELETE FROM invitations WHERE tenant = ? AND id = ?", (state.tenant, invite_id),
                ).rowcount != 1:
                    raise absent()

        @router.post("/invitations/accept")
        def accept(request: Request, response: Response, data: LinkInput = body(LinkInput)):
            token_hash = digest(data.token)
            with self.store.connect() as conn:
                state = self.verified_session(conn, request, lock_user=True)
                invitation = conn.execute(
                    "SELECT tenant FROM invitations WHERE digest = ? AND email = ?",
                    (token_hash, state.email),
                ).fetchone()
                if not invitation:
                    raise invalid_link()
                tenant = invitation[0]
                self.store.lock_organization(conn, tenant)
                if not conn.execute(
                    "DELETE FROM invitations WHERE digest = ? AND email = ? AND expires > ? RETURNING id",
                    (token_hash, state.email, self.now()),
                ).fetchone():
                    raise invalid_link()
                conn.execute(
                    "INSERT INTO memberships VALUES (?, ?, 'Member') ON CONFLICT DO NOTHING",
                    (tenant, state.user_id),
                )
                return self.rotate(conn, response, request, state, tenant)

    def key_routes(self, router: APIRouter):
        @router.get("/keys")
        def list_keys(request: Request):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                applications = [
                    {"id": row[0], "name": row[1]}
                    for row in conn.execute(
                        "SELECT id, name FROM applications WHERE tenant = ? ORDER BY name, id", (state.tenant,),
                    )
                ]
                keys = [
                    {"id": row[0], "application_id": row[1], "scopes": row[2].split(), "revoked": bool(row[3])}
                    for row in conn.execute(
                        "SELECT k.id, k.app, k.scopes, k.revoked FROM api_keys k JOIN applications a ON a.id = k.app "
                        "WHERE a.tenant = ? ORDER BY k.id", (state.tenant,),
                    )
                ]
                return {"applications": applications, "keys": keys}

        @router.post("/keys", status_code=201)
        def issue(request: Request, data: KeyInput = body(KeyInput)):
            if len(set(data.scopes)) != len(data.scopes):
                raise APIError(422, "invalid_account_input", "Choose distinct key scopes")
            with self.workspace_transaction(request, owner=True) as (conn, state):
                if conn.execute(
                    "SELECT 1 FROM applications WHERE id = ? AND tenant = ?", (data.application_id, state.tenant),
                ).fetchone() is None:
                    raise absent()
                key_id, secret = self.store.insert_key(conn, data.application_id, tuple(data.scopes))
                return {"id": key_id, "api_key": secret}

        @router.delete("/keys/{key_id}", status_code=204)
        def revoke(request: Request, key_id: str):
            with self.workspace_transaction(request, owner=True) as (conn, state):
                if conn.execute(
                    "UPDATE api_keys SET revoked = 1 FROM applications a "
                    "WHERE a.id = api_keys.app AND a.tenant = ? AND api_keys.id = ?", (state.tenant, key_id),
                ).rowcount != 1:
                    raise absent()
