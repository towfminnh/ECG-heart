"""The pinned ECG inference contract, independent of HTTP and storage."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx

REVISION = "52f129379f47ae7d6c7ba93cad9deea91bdfe509"
MODEL_VERSION = f"ptbxl-ecg-resnet@{REVISION}"
MODEL_SHA256 = "2d2232b2c7f3c905c1e9d67c94db75ed03476c2b3260c0b783376ec910210ab8"
CONFIG_SHA256 = "a4810ea0b473a48ac258c5ee645e32c668294805f80112cb8548fa28d1498469"
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
THRESHOLDS = (0.45, 0.25, 0.40, 0.40, 0.25)


class InvalidRecording(ValueError):
    pass


class InvalidModelOutput(ValueError):
    pass


@dataclass(frozen=True)
class Prediction:
    scores: dict[str, float]
    labels: list[str]


def validate_samples(samples: object) -> np.ndarray:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            signal = np.asarray(samples, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        raise InvalidRecording("Invalid ECG sample values") from None
    if signal.shape != (12, 1000) or not np.isfinite(signal).all():
        raise InvalidRecording("Expected 12 leads of 1000 finite float32 samples")
    if np.any(signal.min(axis=1) == signal.max(axis=1)):
        raise InvalidRecording("Each ECG lead must vary")
    return signal


def normalize(samples: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (samples - mean[:, None]) / std[:, None]
    if not np.isfinite(normalized).all():
        raise InvalidRecording("ECG samples overflow normalization")
    return normalized[None, :, :]


def threshold_labels(scores) -> list[str]:
    return [label for label, score, threshold in zip(LABELS, scores, THRESHOLDS, strict=True) if score >= threshold]


def verified_bytes(path: Path, expected: str) -> bytes:
    try:
        # A bounded read also rejects larger files without loading them entirely.
        with path.open("rb") as stream:
            content = stream.read(1_000_000)
            if stream.read(1):
                raise ValueError("Model release file exceeds its size limit")
    except OSError:
        raise ValueError("Model release file is missing or unreadable") from None
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Model release hash mismatch")
    return content


class OnnxModel:
    version = MODEL_VERSION

    def __init__(self, directory: Path):
        config = json.loads(verified_bytes(directory / "config.json", CONFIG_SHA256))
        model_bytes = verified_bytes(directory / "resnet_s23.onnx", MODEL_SHA256)
        graph = onnx.load_model_from_string(model_bytes)
        # The pinned graph only contains a flat set of standard ONNX operators.
        if (
            [(op.domain, op.version) for op in graph.opset_import] != [("", 17)]
            or graph.functions
            or any(node.domain for node in graph.graph.node)
            or any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in graph.graph.initializer)
        ):
            raise ValueError("Unexpected ONNX graph release")
        onnx.checker.check_model(graph)
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
        inputs = [(item.name, item.shape, item.type) for item in self.session.get_inputs()]
        outputs = [(item.name, item.shape, item.type) for item in self.session.get_outputs()]
        if inputs != [("ecg", [1, 12, 1000], "tensor(float)")] or outputs != [("logits", [1, 5], "tensor(float)")]:
            raise ValueError("Unexpected ONNX input or output contract")
        self.providers = self.session.get_providers()
        self.mean = np.array(config["input"]["mean"], dtype=np.float32)
        self.std = np.array(config["input"]["std"], dtype=np.float32)

    def prepare(self, samples: object) -> np.ndarray:
        return normalize(validate_samples(samples), self.mean, self.std)

    def predict_prepared(self, normalized: np.ndarray) -> Prediction:
        logits = self.session.run(["logits"], {"ecg": normalized})[0]
        if logits.shape != (1, 5) or not np.isfinite(logits).all():
            raise InvalidModelOutput("Invalid inference output")
        # Clipping avoids exp overflow and preserves scores at float64 precision.
        values = (1 / (1 + np.exp(-np.clip(logits[0].astype(np.float64), -700, 700)))).tolist()
        return Prediction(dict(zip(LABELS, values, strict=True)), threshold_labels(values))

    def predict(self, samples: object) -> Prediction:
        return self.predict_prepared(self.prepare(samples))
