"""Stage and verify the pinned public checkpoint and sample recording."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from cardiovision.demo import FIXTURE, FIXTURE_HASHES
from cardiovision.inference import CONFIG_SHA256, MODEL_SHA256, REVISION, verified_bytes

MODEL_URL = f"https://huggingface.co/MHkhan50/ptbxl-ecg-resnet/resolve/{REVISION}"
FIXTURE_URL = "https://physionet.org/files/ptb-xl/1.0.3/records100/00000"


def stage(url: str, target: Path, digest: str) -> None:
    try:
        verified_bytes(target, digest)
        return
    except ValueError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            with urlopen(url, timeout=30) as response:
                file.write(response.read(1_000_001))
            file.close()
            verified_bytes(temporary, digest)
            temporary.chmod(0o644)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".local"))
    args = parser.parse_args()
    for name, digest in {"resnet_s23.onnx": MODEL_SHA256, "config.json": CONFIG_SHA256}.items():
        stage(f"{MODEL_URL}/{name}", args.directory / "model" / name, digest)
    for extension, digest in FIXTURE_HASHES.items():
        name = f"{FIXTURE}.{extension}"
        stage(f"{FIXTURE_URL}/{name}", args.directory / "fixture" / name, digest)
    print("Verified the pinned model, configuration and public fixture")


if __name__ == "__main__":
    main()
