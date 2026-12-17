import os
from shutil import copyfile
from pathlib import Path

import numpy as np
import pytest

from cardiovision.inference import (
    LABELS,
    InvalidRecording,
    OnnxModel,
    normalize,
    threshold_labels,
    validate_samples,
)


def test_normalization_uses_each_leads_statistics():
    samples = np.tile(np.arange(1000, dtype=np.float32), (12, 1))
    normalized = normalize(samples, np.arange(12), np.full(12, 2))
    assert normalized.shape == (1, 12, 1000)
    assert normalized.dtype == np.float32
    assert normalized[0, 6, 10] == 2
    assert normalized[0, 0, 10] == 5


def test_thresholds_are_inclusive_and_ordered():
    assert threshold_labels([0.45, 0.249, 0.41, 0.40, 0.24]) == ["NORM", "STTC", "CD"]


@pytest.mark.parametrize("bad_value", [float("inf"), float("nan"), 1e40])
def test_invalid_signal_is_rejected_before_inference(bad_value):
    samples = np.tile(np.arange(1000, dtype=float), (12, 1))
    samples[2, 30] = bad_value
    with pytest.raises(InvalidRecording):
        validate_samples(samples)


def test_missing_model_prevents_session_initialization(tmp_path):
    with pytest.raises(ValueError, match="release"):
        OnnxModel(tmp_path)


@pytest.mark.parametrize("corrupt_file", ["config.json", "resnet_s23.onnx"])
@pytest.mark.skipif(os.environ.get("CARDIO_REAL_TEST") != "1", reason="public assets required")
def test_release_refuses_a_mismatched_artifact_or_config(tmp_path, corrupt_file):
    for name in ("config.json", "resnet_s23.onnx"):
        copyfile(Path(".local/model") / name, tmp_path / name)
    with (tmp_path / corrupt_file).open("ab") as changed:
        changed.write(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        OnnxModel(tmp_path)


@pytest.mark.skipif(os.environ.get("CARDIO_REAL_TEST") != "1", reason="public assets required")
def test_pinned_cpu_model_on_public_recording():
    from cardiovision.demo import public_recording

    model = OnnxModel(Path(".local/model"))
    recording = public_recording(Path(".local/fixture"))
    first = model.predict(recording["samples"])
    second = model.predict(recording["samples"])
    assert model.providers == ["CPUExecutionProvider"]
    assert list(first.scores) == list(LABELS)
    assert all(0 <= score <= 1 for score in first.scores.values())
    assert first.scores == pytest.approx(second.scores, abs=1e-6)
    assert first.labels == threshold_labels(list(first.scores.values()))
