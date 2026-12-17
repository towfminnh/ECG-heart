"""Local HTTP interface for the versioned prediction and usage API."""

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter, time
from typing import Annotated, Literal
from uuid import uuid4

import psycopg
from fastapi import APIRouter, FastAPI, Request, Security
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from cardiovision.inference import LEADS, InvalidRecording, OnnxModel, verified_bytes
from cardiovision.mail import deliver
from cardiovision.postgres import PostgresStore
from cardiovision.store import Principal, QuotaExceeded, Store, configured_store
from cardiovision.website import WEB, mount_website

BODY_LIMIT = 512 * 1024
PUBLIC_SAMPLE_SHA256 = "039fa4efb6fa41dc635f910073f0f4346817b077d733c2c6d541f6e524d49f47"
DEMO_MINUTE_LIMIT = 12
LOGGER = logging.getLogger(__name__)
AUTH = HTTPBearer(auto_error=False)
Credentials = Annotated[HTTPAuthorizationCredentials | None, Security(AUTH)]
FiniteSample = Annotated[StrictFloat, Field(allow_inf_nan=False)]
Channel = Annotated[list[FiniteSample], Field(min_length=1000, max_length=1000)]


class ECGPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    sampling_rate_hz: Annotated[StrictInt, Field(ge=100, le=100)]
    units: Literal["mV"]
    lead_order: Annotated[list[str], Field(min_length=12, max_length=12)]
    samples: Annotated[list[Channel], Field(min_length=12, max_length=12)]


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    scores: dict[str, float]
    predicted_labels: list[str]


class UsageResponse(BaseModel):
    utc_day: str
    minute_limit: int
    daily_limit: int
    reserved_requests: int
    successful_requests: int


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers


def error_response(request: Request, error: APIError) -> JSONResponse:
    return JSONResponse(
        {"code": error.code, "message": error.message, "request_id": request.state.request_id},
        status_code=error.status,
        headers=error.headers,
    )


async def bounded_body(request: Request) -> bytearray:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            raise APIError(422, "invalid_ecg", "Invalid ECG payload") from None
        if declared_size > BODY_LIMIT:
            raise APIError(413, "body_too_large", "Request body exceeds the byte limit")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > BODY_LIMIT:
                raise APIError(413, "body_too_large", "Request body exceeds the byte limit")
            body.extend(chunk)
    except ClientDisconnect:
        raise APIError(422, "invalid_ecg", "Incomplete request body") from None
    return body


def default_store() -> Store:
    return configured_store(
        minute_limit=int(os.environ.get("CARDIO_MINUTE_LIMIT", "30")),
        daily_limit=int(os.environ.get("CARDIO_DAILY_LIMIT", "300")),
    )


def create_app(
    *,
    store: Store | None = None,
    model_loader: Callable[[], OnnxModel] | None = None,
    clock: Callable[[], float] = time,
    mailer=deliver,
) -> FastAPI:
    if store is None:
        store = default_store()
    inference_slot = BoundedSemaphore(1)
    demo_lock = Lock()
    demo_minute = -1
    demo_count = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        try:
            store.initialize()
        except (OSError, sqlite3.Error, psycopg.Error):
            LOGGER.warning("Storage initialization failed")
        try:
            app.state.model = model_loader() if model_loader else OnnxModel(
                Path(os.environ.get("CARDIO_MODEL_DIR", ".local/model"))
            )
        except Exception:
            LOGGER.warning("Pinned model release could not be loaded")
        app.state.public_sample = None
        try:
            content = verified_bytes(WEB / "public-sample.json", PUBLIC_SAMPLE_SHA256)
            app.state.public_recording = ECGPayload.model_validate_json(content)
            app.state.public_sample = content
        except ValueError:
            LOGGER.warning("Pinned public ECG sample could not be loaded")
        yield

    app = FastAPI(title="CardioVision Cloud", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        if request.url.path.startswith(("/portal/", "/workspace", "/v1/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, error: APIError):
        return error_response(request, error)

    @app.exception_handler(sqlite3.Error)
    @app.exception_handler(psycopg.Error)
    async def handle_storage_error(request: Request, _error: Exception):
        LOGGER.warning("Storage operation failed")
        return error_response(request, APIError(503, "storage_unavailable", "Usage storage is unavailable"))

    def require_key(request: Request, credentials: HTTPAuthorizationCredentials | None, scope: str) -> Principal:
        principal = None
        if credentials and len(request.headers.getlist("authorization")) == 1:
            principal = store.authenticate(credentials.credentials)
        if principal is None:
            raise APIError(401, "invalid_key", "A valid key is required", {"WWW-Authenticate": "Bearer"})
        if scope not in principal.scopes:
            raise APIError(403, "missing_scope", "The key lacks the required permission")
        return principal

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        if app.state.model is None or not store.ready():
            raise APIError(503, "not_ready", "Service dependencies are not ready")
        return {"status": "ready"}

    @app.get("/v1/usage", response_model=UsageResponse)
    def usage(request: Request, credentials: Credentials):
        principal = require_key(request, credentials, "usage:read")
        return store.usage(principal.tenant, int(clock()))

    def run_model(model, prepared):
        if not inference_slot.acquire(timeout=2):
            raise TimeoutError("Inference slot unavailable")
        try:
            return model.predict_prepared(prepared)
        finally:
            inference_slot.release()

    @app.get("/demo/sample.json", include_in_schema=False)
    def demo_sample():
        if app.state.public_sample is None:
            raise APIError(503, "sample_unavailable", "Public ECG sample is unavailable")
        return Response(app.state.public_sample, media_type="application/json")

    def process_demo_prediction(request: Request):
        nonlocal demo_minute, demo_count
        model = app.state.model
        if model is None or app.state.public_sample is None:
            raise APIError(503, "inference_unavailable", "Demo inference is unavailable")
        with demo_lock:
            now = int(clock())
            minute, second = divmod(now, 60)
            if minute != demo_minute:
                demo_minute, demo_count = minute, 0
            if demo_count >= DEMO_MINUTE_LIMIT:
                raise APIError(429, "demo_limit_reached", "Demo limit reached", {"Retry-After": str(60 - second)})
            demo_count += 1
        try:
            prepared = model.prepare(app.state.public_recording.samples)
            prediction = run_model(model, prepared)
        except Exception:
            LOGGER.warning("Public demo inference failed")
            raise APIError(503, "inference_unavailable", "Demo inference is unavailable") from None
        return PredictionResponse(
            request_id=request.state.request_id, model_version=model.version,
            scores=prediction.scores, predicted_labels=prediction.labels,
        )

    @app.post("/demo/prediction", response_model=PredictionResponse, include_in_schema=False)
    async def demo_prediction(request: Request, response: Response):
        await require_empty_sample(request)
        if isinstance(store, PostgresStore) and "tdm_session" in request.cookies:
            raise APIError(403, "workspace_required", "Run the sample through your workspace")
        response.headers["Cache-Control"] = "no-store"
        return await run_in_threadpool(process_demo_prediction, request)

    async def require_empty_sample(request: Request):
        try:
            async for chunk in request.stream():
                if chunk:
                    raise APIError(422, "demo_body_not_allowed", "The demo uses a fixed public ECG sample")
        except ClientDisconnect:
            raise APIError(422, "demo_body_not_allowed", "The demo uses a fixed public ECG sample") from None

    def process_prediction(request: Request, tenant: str, raw: bytearray | None, authorize):
        model = app.state.model
        if model is None:
            raise APIError(503, "inference_unavailable", "Inference is unavailable")
        try:
            if raw is None and app.state.public_sample is None:
                raise APIError(503, "sample_unavailable", "Public ECG sample is unavailable")
            payload = app.state.public_recording if raw is None else ECGPayload.model_validate_json(raw)
            if tuple(payload.lead_order) != LEADS:
                raise InvalidRecording("Invalid lead order")
            prepared = model.prepare(payload.samples)
        except (ValidationError, InvalidRecording):
            raise APIError(422, "invalid_ecg", "Invalid ECG payload") from None

        request_id = request.state.request_id
        try:
            reservation = store.reserve(tenant, clock, request_id, authorize=authorize)
        except QuotaExceeded as exc:
            raise APIError(429, "quota_exhausted", "Prediction limit reached", {"Retry-After": str(exc.retry_after)}) from None

        start = perf_counter()
        try:
            prediction = run_model(model, prepared)
        except Exception:
            store.finish(reservation, "inference_error", int((perf_counter() - start) * 1000), model.version)
            LOGGER.warning("Prediction inference failed")
            raise APIError(503, "inference_unavailable", "Inference is unavailable") from None

        store.finish(reservation, "success", int((perf_counter() - start) * 1000), model.version)
        return PredictionResponse(
            request_id=request_id,
            model_version=model.version,
            scores=prediction.scores,
            predicted_labels=prediction.labels,
        )

    def process_bearer_prediction(request, credentials, raw):
        principal = require_key(request, credentials, "predictions:write")

        def recheck(conn):
            if conn.execute(
                "SELECT 1 FROM api_keys WHERE id = ? AND revoked = 0", (principal.key_id,)
            ).fetchone() is None:
                raise APIError(401, "invalid_key", "A valid key is required", {"WWW-Authenticate": "Bearer"})

        return process_prediction(request, principal.tenant, raw, recheck)

    @app.post(
        "/v1/predictions",
        response_model=PredictionResponse,
        openapi_extra={"requestBody": {"required": True, "content": {"application/json": {"schema": ECGPayload.model_json_schema()}}}},
    )
    async def predict(request: Request, credentials: Credentials):
        raw = await bounded_body(request)
        return await run_in_threadpool(process_bearer_prediction, request, credentials, raw)

    if isinstance(store, PostgresStore):
        from cardiovision.portal import Portal
        router = APIRouter(prefix="/portal", include_in_schema=False)
        portal = Portal(store, clock, mailer)
        portal.account_routes(router)
        portal.organization_routes(router)

        def process_workspace_prediction(request, raw):
            with store.connect() as conn:
                session = portal.workspace(conn, request)
            return process_prediction(request, session.tenant, raw, lambda conn: portal.workspace(conn, request))

        @router.post("/predictions", response_model=PredictionResponse)
        async def portal_predict(request: Request):
            return await run_in_threadpool(process_workspace_prediction, request, await bounded_body(request))

        @router.post("/predictions/sample", response_model=PredictionResponse)
        async def portal_sample(request: Request):
            await require_empty_sample(request)
            return await run_in_threadpool(process_workspace_prediction, request, None)

        @router.get("/usage", response_model=UsageResponse)
        def portal_usage(request: Request):
            with portal.workspace_transaction(request) as (conn, session):
                return store.read_usage(conn, session.tenant, int(clock()))

        portal.key_routes(router)
        app.include_router(router)

    mount_website(app, portal=isinstance(store, PostgresStore))
    return app


app = create_app()
