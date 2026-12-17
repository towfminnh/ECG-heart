import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cardiovision.api import create_app
from cardiovision.demo import public_recording
from cardiovision.inference import LABELS, LEADS, MODEL_VERSION, OnnxModel
from test_api import RuntimeBoundary
from cardiovision.store import Store
from cardiovision import website


def test_website_pages_and_navigation(tmp_path):
    def unavailable():
        raise ValueError("model unavailable")

    evidence = json.loads(Path("docs/evidence/fold10.json").read_bytes())
    with TestClient(create_app(store=Store(tmp_path / "state.db"), model_loader=unavailable)) as client:
        for path, heading in {
            "/": "ECG inference for research",
            "/evaluation": "Fold-10 evaluation",
            "/api-docs": "ECG prediction API",
        }.items():
            response = client.get(path)
            assert response.status_code == 200
            assert heading in response.text
            assert f'href="{path}" aria-current="page"' in response.text
        assert f'{evidence["macro_auroc"]:.4f}' in client.get("/evaluation").text
        assert f'{evidence["evaluated_records"]:,}' in client.get("/evaluation").text
        assert client.get("/evaluation/evidence.json").json() == evidence
        guide = client.get("/api-docs").text
        assert 'href="/docs"' in guide and 'href="/openapi.json"' in guide
        assert client.get("/docs").status_code == 200
        assert client.get("/assets/site.css").status_code == 200
        assert client.get("/assets/hero.webp").headers["content-type"] == "image/webp"


def test_public_brand_and_research_journey(public_app):
    client, _, model, _ = public_app
    model.before_predict = lambda: pytest.fail("Reading benchmark evidence must not run inference")
    for path in ("/", "/evaluation", "/api-docs"):
        page = client.get(path).text
        assert '<html lang="vi"' in page
        assert 'id="language"' in page
        assert 'src="/assets/tdm-logo.webp"' in page
        assert 'href="/assets/tdm-logo.webp"' in page
    assert client.get("/assets/tdm-logo.webp").headers["content-type"] == "image/webp"
    demo = client.get("/").text
    assert 'href="#sample"' in demo
    assert 'href="#fold10-case"' in demo
    assert 'id="fold10-case"' in demo
    assert 'href="/evaluation#per-label"' in demo
    assert 'id="per-label"' in client.get("/evaluation").text
    assert "0.0255" in demo and "0.25" in demo


def test_api_docs_use_configured_portal_origin(public_app, monkeypatch):
    client, _, _, _ = public_app
    monkeypatch.setenv("CARDIO_PORTAL_ORIGIN", "https://ecg.example.test/")
    guide = client.get("/api-docs", headers={"Host": "different.example.test"}).text
    assert "https://ecg.example.test/demo/sample.json" in guide
    assert "https://ecg.example.test/v1/predictions" in guide
    assert "different.example.test" not in guide


@pytest.mark.parametrize("altered", [None, b"invalid JSON", b'{"score":0.25}'])
def test_missing_or_damaged_case_is_suppressed(public_app, tmp_path, monkeypatch, altered):
    client, _, _, _ = public_app
    evidence = tmp_path / "case.json"
    if altered is not None:
        evidence.write_bytes(altered)
    monkeypatch.setattr(website, "CASE_EVIDENCE", evidence)
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="run"' in page.text
    assert "#fold10-case" not in page.text
    assert 'id="fold10-case"' not in page.text


@pytest.fixture
def public_app(tmp_path):
    store = Store(tmp_path / "state.db")
    model = RuntimeBoundary()
    now = [61.0]
    with TestClient(create_app(store=store, model_loader=lambda: model, clock=lambda: now[0])) as client:
        yield client, store, model, now


def test_demo_uses_the_pinned_sample_and_preserves_tenant_usage(public_app):
    client, store, _, _ = public_app
    sample = client.get("/demo/sample.json").json()
    assert sample["sampling_rate_hz"] == 100 and sample["units"] == "mV"
    assert tuple(sample["lead_order"]) == LEADS
    assert len(sample["samples"]) == 12
    assert all(len(channel) == 1000 for channel in sample["samples"])
    tenant = store.create_organization("Research")
    app_id = store.create_application(tenant, "Client")
    _, secret = store.issue_key(app_id, ("predictions:write", "usage:read"))
    headers = {"Authorization": f"Bearer {secret}"}

    demo = client.post("/demo/prediction", headers=headers)
    assert demo.status_code == 200
    assert demo.headers["cache-control"] == "no-store"
    assert list(demo.json()["scores"]) == list(LABELS)
    assert demo.json()["model_version"] == "test-release"
    assert client.get("/v1/usage", headers=headers).json()["reserved_requests"] == 0
    assert client.post("/v1/predictions", json=sample).status_code == 401
    authenticated = client.post("/v1/predictions", headers=headers, json=sample)
    assert authenticated.json()["scores"] == demo.json()["scores"]


def test_demo_rejects_payload_and_sanitizes_failures(public_app, caplog):
    client, _, model, _ = public_app
    marker = "private-waveform-value"
    response = client.post("/demo/prediction", content=iter([marker.encode()]))
    assert response.status_code == 422
    assert marker not in response.text + caplog.text
    model.fail = True
    failure = client.post("/demo/prediction")
    assert failure.status_code == 503
    assert failure.json()["code"] == "inference_unavailable"
    assert "private details" not in failure.text + caplog.text
    model.fail = False
    assert client.post("/demo/prediction").status_code == 200


def test_demo_quota_is_atomic_and_recovers_next_minute(public_app):
    client, _, _, now = public_app
    for _ in range(11):
        assert client.post("/demo/prediction").status_code == 200
    barrier = Barrier(2)

    def run():
        barrier.wait(timeout=5)
        return client.post("/demo/prediction")

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: run(), range(2)))
    assert sorted(response.status_code for response in responses) == [200, 429]
    blocked = next(response for response in responses if response.status_code == 429)
    assert blocked.headers["retry-after"] == "59"
    assert blocked.json()["code"] == "demo_limit_reached"
    now[0] = 120
    assert client.post("/demo/prediction").status_code == 200


def test_demo_prediction_with_missing_model(tmp_path):
    def unavailable():
        raise ValueError("missing model details")

    with TestClient(create_app(store=Store(tmp_path / "state.db"), model_loader=unavailable)) as client:
        response = client.post("/demo/prediction")
        assert response.status_code == 503
        assert "missing model details" not in response.text
        assert client.get("/demo/sample.json").status_code == 200


def test_demo_matches_real_cpu_model(tmp_path):
    directory = Path(".local/model")
    fixture = Path(".local/fixture")
    if not (directory.is_dir() and fixture.is_dir()):
        pytest.skip("Stage the pinned checkpoint and WFDB sample to verify the public demo")
    model = OnnxModel(directory)
    with TestClient(create_app(store=Store(tmp_path / "state.db"), model_loader=lambda: model)) as client:
        recording = client.get("/demo/sample.json").json()
        assert recording == public_recording(fixture)
        expected = model.predict(recording["samples"])
        response = client.post("/demo/prediction")
        assert response.status_code == 200
        assert response.json()["model_version"] == MODEL_VERSION
        assert response.json()["scores"] == expected.scores
        assert response.json()["predicted_labels"] == expected.labels


@pytest.mark.skipif(not os.environ.get("CARDIO_FOLD10_DIR"), reason="Stage the public Fold-10 data")
def test_public_case_reproduces_through_the_serving_pipeline(tmp_path):
    import wfdb

    from cardiovision.evaluation import select_cohort, verified_metadata
    from cardiovision.inference import CONFIG_SHA256, MODEL_SHA256, verified_bytes
    from cardiovision.recording import samples_from_record

    root = Path(os.environ["CARDIO_FOLD10_DIR"])
    checksums = verified_metadata(root)
    case = json.loads(website.CASE_EVIDENCE.read_bytes())
    record = Path("records100/00000/00573_lr")
    assert case["record"] == record.as_posix()
    assert case["dataset"] == "PTB-XL 1.0.3" and case["fold"] == 10
    assert dict(select_cohort(root).records)[record] == tuple(case["reference_labels"]) == ("STTC", "HYP")
    for ext in ("hea", "dat"):
        filename = record.with_suffix(f".{ext}")
        assert case["record_sha256"][ext] == checksums[filename.as_posix()]
        verified_bytes(root / filename, case["record_sha256"][ext])

    store = Store(tmp_path / "state.db")
    model = OnnxModel(Path(".local/model"))
    with TestClient(create_app(store=store, model_loader=lambda: model)) as client:
        organization = store.create_organization("Public benchmark verification")
        app = store.create_application(organization, "Evaluation client")
        _, key = store.issue_key(app, ("predictions:write",))
        prediction = client.post("/v1/predictions", headers={"Authorization": f"Bearer {key}"}, json={
            "sampling_rate_hz": 100, "units": "mV", "lead_order": list(LEADS),
            "samples": samples_from_record(wfdb.rdrecord(str(root / record))).tolist(),
        })
        assert prediction.status_code == 200
        result = prediction.json()
        assert result["model_version"] == case["model_version"] == MODEL_VERSION
        assert case["model_sha256"] == MODEL_SHA256 and case["config_sha256"] == CONFIG_SHA256
        assert result["scores"]["HYP"] == pytest.approx(case["score"], abs=1e-6)
        assert result["scores"]["HYP"] < case["threshold"] == 0.25
        assert result["predicted_labels"] == case["predicted_labels"] == ["MI", "STTC", "CD"]


def test_workspace_is_available_only_in_portal_storage_profile(pg_dsn):
    from cardiovision.postgres import PostgresStore

    with TestClient(create_app(store=PostgresStore(pg_dsn), model_loader=lambda: None)) as client:
        workspace = client.get("/workspace?next=test")
        assert workspace.status_code == 200
        assert 'id="tdm-workspace"' in workspace.text
        assert 'lang="vi"' in workspace.text
        assert 'Cache-Control' in workspace.headers
        assert 'href="/workspace"' in client.get("/").text
