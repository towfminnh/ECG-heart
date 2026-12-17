import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from cardiovision.api import BODY_LIMIT, create_app
from cardiovision.inference import LABELS, LEADS, Prediction, validate_samples
from cardiovision.postgres import PostgresStore
from cardiovision.store import Store


class RuntimeBoundary:
    version = "test-release"
    fail = False
    before_predict = None

    def prepare(self, samples):
        return validate_samples(samples)

    def predict_prepared(self, prepared):
        if self.before_predict:
            self.before_predict()
        if self.fail:
            raise RuntimeError("private details must remain internal")
        return Prediction(dict.fromkeys(LABELS, 0.9), list(LABELS))


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def recording():
    return {"sampling_rate_hz": 100, "units": "mV", "lead_order": list(LEADS), "samples": [[0.1, 0.2] * 500 for _ in LEADS]}


@pytest.fixture
def service(make_store):
    store = make_store(minute_limit=1, daily_limit=2)
    store.initialize()
    model = RuntimeBoundary()
    keys = []
    for name in ("A", "B"):
        tenant = store.create_organization(name)
        application = store.create_application(tenant, "API client")
        keys.append(store.issue_key(application, ("predictions:write", "usage:read")))
    usage_only = store.issue_key(application, ("usage:read",))[1]
    with TestClient(create_app(store=store, model_loader=lambda: model, clock=lambda: 61)) as client:
        yield client, store, model, keys, usage_only


def test_health_and_prediction_with_scoped_usage(service, recording):
    client, _, _, keys, _ = service
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert "/v1/predictions" in client.get("/openapi.json").json()["paths"]
    a_headers, b_headers = [bearer(key) for _, key in keys]
    prediction = client.post("/v1/predictions", headers=a_headers, json=recording)
    assert prediction.status_code == 200
    output = prediction.json()
    assert list(output["scores"]) == list(LABELS)
    assert output["predicted_labels"] == list(LABELS)
    assert output["request_id"] and output["model_version"] == "test-release"
    assert prediction.headers["X-Request-ID"] == output["request_id"]
    assert client.get("/v1/usage", headers=a_headers).json()["successful_requests"] == 1
    assert client.get("/v1/usage?tenant=A", headers=b_headers).json()["reserved_requests"] == 0
    assert client.post("/v1/predictions", headers=a_headers, json=recording).status_code == 429
    assert client.post("/v1/predictions", headers=b_headers, json=recording).status_code == 200


@pytest.mark.parametrize("case", ["missing", "rate", "rate_string", "units", "order", "lead_count", "shape", "bool", "string", "nan", "overflow", "constant", "unknown", "malformed"])
def test_invalid_ecg_is_sanitized_and_consumes_no_quota(service, recording, case):
    client, _, _, keys, _ = service
    headers = bearer(keys[0][1])
    marker = "private_patient_payload_marker"
    if case == "missing":
        del recording["samples"]
    if case in {"rate", "rate_string"}:
        recording["sampling_rate_hz"] = 99 if case == "rate" else "100"
    if case == "units":
        recording["units"] = "V"
    if case == "order":
        recording["lead_order"].reverse()
    if case == "lead_count":
        recording["lead_order"].pop()
    if case == "shape":
        recording["samples"][0].pop()
    if case in {"bool", "string", "nan", "overflow"}:
        recording["samples"][0][0] = {"bool": True, "string": marker, "nan": float("nan"), "overflow": 1e100}[case]
    if case == "constant":
        recording["samples"][0] = [0.1] * 1000
    if case == "unknown":
        recording["identifier"] = marker
    data = b'{"incomplete":' if case == "malformed" else json.dumps(recording).encode()
    response = client.post("/v1/predictions", headers=headers, content=data)
    assert response.status_code == 422
    assert set(response.json()) == {"code", "message", "request_id"}
    assert marker not in response.text
    assert client.get("/v1/usage", headers=headers).json()["reserved_requests"] == 0


def test_body_limit_applies_without_trusting_content_length(service, recording):
    client, _, _, keys, _ = service
    data = json.dumps(recording).encode().ljust(BODY_LIMIT)
    assert client.post("/v1/predictions", headers=bearer(keys[0][1]), content=data).status_code == 200
    for headers in ({}, {"Content-Length": "10"}):
        too_large = client.post("/v1/predictions", content=iter([data, b" "]), headers=headers)
        assert too_large.status_code == 413


def test_missing_invalid_revoked_and_wrong_scope_keys(service, recording):
    client, store, _, keys, usage_only = service
    assert client.post("/v1/predictions", json=recording).status_code == 401
    assert client.get("/v1/usage", headers=bearer("fake-key")).status_code == 401
    assert client.post("/v1/predictions", headers=bearer(usage_only), json=recording).status_code == 403
    assert store.revoke_key(keys[0][0])
    assert client.get("/v1/usage", headers=bearer(keys[0][1])).status_code == 401
    assert client.post("/v1/predictions", headers=bearer(keys[1][1]), json=recording).status_code == 200


def test_inference_failure_consumes_only_reservation(service, recording, caplog):
    client, store, model, keys, _ = service
    headers = bearer(keys[0][1])
    model.fail = True
    observed = []

    def verify_commit():
        tenant = store.authenticate(keys[0][1]).tenant
        observed.append(store.usage(tenant, 61)["reserved_requests"])

    model.before_predict = verify_commit
    response = client.post("/v1/predictions", headers=headers, json=recording)
    assert observed == [1]
    assert response.status_code == 503
    assert "private details" not in response.text + caplog.text
    assert keys[0][1] not in response.text + caplog.text
    assert client.post("/v1/predictions", headers=headers, json=recording).status_code == 429
    usage = client.get("/v1/usage", headers=headers).json()
    assert (usage["reserved_requests"], usage["successful_requests"]) == (1, 0)
    with store.connect() as conn:
        event = conn.execute("SELECT * FROM request_events").fetchone()
    assert len(event) == 6
    assert event[0] == response.json()["request_id"]
    assert event[3] == "inference_error"


def test_concurrent_requests_compete_for_one_reservation(service, recording):
    client, _, _, keys, _ = service
    headers = bearer(keys[0][1])
    barrier = Barrier(2)

    def predict():
        barrier.wait(timeout=5)
        return client.post("/v1/predictions", headers=headers, json=recording)

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(predict) for _ in range(2)]
        responses = [call.result() for call in calls]
    assert sorted(result.status_code for result in responses) == [200, 429]
    assert next(result for result in responses if result.status_code == 429).headers["Retry-After"] == "59"


def test_outcome_write_failure_preserves_reservation_and_sanitizes_error(service, recording):
    client, store, _, keys, _ = service
    if isinstance(store, PostgresStore):
        with store.connect() as conn:
            conn.execute("ALTER TABLE request_events ADD CHECK (duration_ms < 0)")
    else:
        with sqlite3.connect(store.path) as conn:
            conn.execute(
                "CREATE TRIGGER unavailable_outcome BEFORE INSERT ON request_events "
                "BEGIN SELECT RAISE(ABORT, 'internal failure marker'); END"
            )
    headers = bearer(keys[0][1])
    response = client.post("/v1/predictions", headers=headers, json=recording)
    assert response.status_code == 503
    assert response.json()["code"] == "storage_unavailable"
    assert "internal failure marker" not in response.text
    counts = client.get("/v1/usage", headers=headers).json()
    assert (counts["reserved_requests"], counts["successful_requests"]) == (1, 0)


def test_readiness_handles_missing_model_and_storage(tmp_path, service):
    store = Store(tmp_path / "bad.db")

    def missing_model():
        raise ValueError("missing file")

    with TestClient(create_app(store=store, model_loader=missing_model)) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
    client, store, model, keys, _ = service
    if isinstance(store, PostgresStore):
        with store.connect() as conn:
            conn.execute("DROP TABLE schema_version")
    else:
        store.path.rename(store.path.with_suffix(".unavailable"))
    assert client.get("/health/ready").status_code == 503
    assert client.post("/v1/predictions", headers=bearer(keys[0][1]), json={}).status_code == 503
