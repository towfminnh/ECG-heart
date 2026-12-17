"""Public PTB-XL fixture conversion and a small HTTP sample client."""

import argparse
import json
import os
from pathlib import Path

from cardiovision.inference import LEADS, verified_bytes
from cardiovision.recording import samples_from_record

FIXTURE = "00001_lr"
FIXTURE_HASHES = {
    "hea": "051aa38ee3f530df1f2dd35ec097439a54befceef18c60d4157da2a5628aefbb",
    "dat": "308012fb657e1eea29a86902a8576e2e173594bd16f11ec1f45c7445cec97572",
}


def public_recording(directory: Path) -> dict:
    import wfdb

    for extension, digest in FIXTURE_HASHES.items():
        verified_bytes(directory / f"{FIXTURE}.{extension}", digest)
    record = wfdb.rdrecord(str(directory / FIXTURE))
    return {
        "sampling_rate_hz": 100,
        "units": "mV",
        "lead_order": list(LEADS),
        "samples": samples_from_record(record).tolist(),
    }


def main() -> None:
    import httpx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--fixture-dir", type=Path, default=Path(".local/fixture"))
    parser.add_argument("action", choices=["predict", "usage"])
    args = parser.parse_args()
    key = os.environ.get("CARDIO_API_KEY")
    if not key:
        parser.error("Set CARDIO_API_KEY before running the sample client")
    with httpx.Client(base_url=args.base_url, headers={"Authorization": f"Bearer {key}"}, timeout=15) as client:
        if args.action == "predict":
            response = client.post("/v1/predictions", json=public_recording(args.fixture_dir))
        else:
            response = client.get("/v1/usage")
    print(json.dumps(response.json(), indent=2))
    if response.is_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
