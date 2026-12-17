"""Run the two-tenant acceptance scenario against a clean local service."""

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import sleep

import httpx

from cardiovision.demo import public_recording
from cardiovision.inference import LABELS, MODEL_VERSION, threshold_labels


def wait_ready(client: httpx.Client) -> None:
    for _ in range(30):
        try:
            if client.get("/health/ready").status_code == 200:
                return
        except httpx.TransportError:
            pass
        sleep(1)
    raise SystemExit("Local service never became ready")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Smoke check failed: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--fixture-dir", type=Path, default=Path(".local/fixture"))
    parser.add_argument("--compose-project", help="Run the admin CLI and restart through Docker Compose")
    args = parser.parse_args()
    compose = ["docker", "compose", "-p", args.compose_project] if args.compose_project else None
    prefix = [*compose, "exec", "-T", "api", ".venv/bin/python"] if compose else [sys.executable]

    def admin(*command: str) -> dict:
        completed = subprocess.run(
            [*prefix, "-m", "cardiovision.admin", *command],
            check=True, capture_output=True, text=True, timeout=20,
        )
        return json.loads(completed.stdout)

    with httpx.Client(base_url=args.base_url, timeout=5) as client:
        wait_ready(client)
        check(client.get("/health/live").status_code == 200, "liveness")
        records = []
        for name in ("Research Lab A", "Research Lab B"):
            tenant = admin("create-org", name)["organization_id"]
            application = admin("create-app", tenant, "Smoke client")["application_id"]
            key = admin("issue-key", application, "--scope", "predictions:write", "--scope", "usage:read")
            records.append((key["key_id"], {"Authorization": f"Bearer {key['api_key']}"}))
        (_, headers_a), (key_b, headers_b) = records
        recording = public_recording(args.fixture_dir)

        def usage(headers: dict[str, str]) -> dict:
            return client.get("/v1/usage", headers=headers).raise_for_status().json()

        check(usage(headers_a)["daily_limit"] == 1, "start the acceptance service with CARDIO_DAILY_LIMIT=1")
        invalid = client.post("/v1/predictions", headers=headers_a, json={**recording, "units": "V"})
        check(invalid.status_code == 422 and "samples" not in invalid.text, "sanitized ECG rejection")
        check(usage(headers_a)["reserved_requests"] == 0, "invalid ECG leaves quota untouched")

        first = client.post("/v1/predictions", headers=headers_a, json=recording).raise_for_status().json()
        check(first["request_id"] and first["model_version"] == MODEL_VERSION, "versioned prediction")
        check(list(first["scores"]) == list(LABELS), "five canonical labels")
        values = list(first["scores"].values())
        check(all(math.isfinite(score) and 0 <= score <= 1 for score in values), "finite scores in range")
        check(first["predicted_labels"] == threshold_labels(values), "inclusive model thresholds")
        limited = client.post("/v1/predictions", headers=headers_a, json=recording)
        check(limited.status_code == 429 and int(limited.headers["Retry-After"]) > 0, "quota with Retry-After")
        check(usage(headers_b)["reserved_requests"] == 0, "tenant B usage is independent")

        gate = Barrier(2)

        def compete() -> int:
            gate.wait(timeout=5)
            return client.post("/v1/predictions", headers=headers_b, json=recording).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(compete) for _ in range(2)]
            check(sorted(call.result() for call in calls) == [200, 429], "only one concurrent reservation succeeds")

        for headers in (headers_a, headers_b):
            counts = usage(headers)
            check(counts["reserved_requests"] == counts["successful_requests"] == 1, "one success per tenant")

        if compose:
            subprocess.run([*compose, "restart", "api"], check=True, timeout=45)
            wait_ready(client)
            check(usage(headers_a)["successful_requests"] == 1, "SQLite counters survive Docker restart")
        admin("revoke-key", key_b)
        check(client.get("/v1/usage", headers=headers_b).status_code == 401, "revocation is immediate")
        check(usage(headers_a)["successful_requests"] == 1, "tenant A remains authorized")
    print("Smoke passed: real ONNX CPU prediction, two tenants, sanitized validation, atomic quota, revocation")


if __name__ == "__main__":
    main()
