"""Evaluate the pinned release on the official PTB-XL 1.0.3 test fold."""

import argparse
import ast
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from cardiovision.inference import (
    CONFIG_SHA256, LABELS, MODEL_SHA256, THRESHOLDS, OnnxModel, threshold_labels, verified_bytes,
)
from cardiovision.recording import samples_from_record

DATA_VERSION = "PTB-XL 1.0.3"
METADATA = {
    "ptbxl_database.csv": "7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b",
    "scp_statements.csv": "ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f",
}
MANIFEST_SHA256 = "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d"


@dataclass(frozen=True)
class Cohort:
    records: list[tuple[Path, tuple[str, ...]]]
    fold_records: int
    patients: int


def select_cohort(root: Path) -> Cohort:
    with (root / "scp_statements.csv").open(newline="", encoding="utf-8") as stream:
        mapping = {
            row[""]: row["diagnostic_class"]
            for row in csv.DictReader(stream)
            if row["diagnostic"] in {"1", "1.0"} and row["diagnostic_class"] in LABELS
        }
    records = []
    fold_records = 0
    eligible_patients = set()
    patient_split = {}
    ecgs = set()
    with (root / "ptbxl_database.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ecg = int(row["ecg_id"])
            patient = int(row["patient_id"].removesuffix(".0"))
            fold = int(row["strat_fold"])
            if patient <= 0 or not 1 <= fold <= 10:
                raise ValueError("Invalid patient or fold")
            if ecg in ecgs:
                raise ValueError("Duplicate ECG")
            ecgs.add(ecg)
            split = max(8, fold)
            if patient_split.setdefault(patient, split) != split:
                raise ValueError("Patient overlap across train, validation and test")
            if fold != 10:
                continue
            fold_records += 1
            try:
                codes = ast.literal_eval(row["scp_codes"])
            except (ValueError, SyntaxError):
                raise ValueError("Invalid SCP codes") from None
            if not isinstance(codes, dict):
                raise ValueError("Invalid SCP codes")
            # The publisher uses statement presence, including codes with likelihood zero.
            classes = {mapping[code] for code in codes if code in mapping}
            if classes:
                filename = row["filename_lr"]
                if not re.fullmatch(r"records100/[0-9]{5}/[0-9]{5}_lr", filename):
                    raise ValueError("Invalid low-resolution path")
                records.append((Path(filename), tuple(label for label in LABELS if label in classes)))
                eligible_patients.add(patient)
    if not records:
        raise ValueError("No eligible fold-10 records")
    return Cohort(records, fold_records, len(eligible_patients))


def ranking_metrics(target, scores):
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    # Advance the curve only after consuming every record with the same score.
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    tp = np.r_[0, np.cumsum(target[order])[ends]]
    fp = np.r_[0, ends + 1] - tp
    positives, negatives = int(tp[-1]), int(fp[-1])
    auc = float(np.trapezoid(tp / positives, fp / negatives)) if positives and negatives else None
    ap = float(np.sum(np.diff(tp) / positives * tp[1:] / (tp[1:] + fp[1:]))) if positives else None
    return auc, ap


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def summarize(truth, scores) -> dict:
    truth, scores = np.asarray(truth), np.asarray(scores)
    if (
        truth.ndim != 2 or truth.shape[1] != len(LABELS) or not len(truth)
        or truth.shape != scores.shape or not np.isin(truth, (0, 1)).all()
        or not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all()
    ):
        raise ValueError("Invalid evaluation arrays")
    truth = truth.astype(bool)
    predicted = np.array([[label in selected for label in LABELS] for selected in map(threshold_labels, scores)])
    results = {}
    for i, (label, threshold) in enumerate(zip(LABELS, THRESHOLDS, strict=True)):
        target, decision = truth[:, i], predicted[:, i]
        tp = int(np.count_nonzero(target & decision))
        fp = int(np.count_nonzero(~target & decision))
        fn = int(np.count_nonzero(target & ~decision))
        tn = len(truth) - tp - fp - fn
        auc, ap = ranking_metrics(target, scores[:, i])
        results[label] = {
            "threshold": threshold, "support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "auroc": auc, "average_precision": ap,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "false_positive_rate": ratio(fp, fp + tn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }

    def macro(metric):
        values = [row[metric] for row in results.values() if row[metric] is not None]
        return float(np.mean(values)) if values else None

    extra = (predicted & ~truth).any(axis=1)
    missing = (truth & ~predicted).any(axis=1)
    record_errors = {
        "exact_match": int(np.count_nonzero(~extra & ~missing)),
        "extra_only": int(np.count_nonzero(extra & ~missing)),
        "missing_only": int(np.count_nonzero(~extra & missing)),
        "extra_and_missing": int(np.count_nonzero(extra & missing)),
    }
    return {
        "macro_auroc": macro("auroc"),
        "macro_average_precision": macro("average_precision"),
        "macro_f1": macro("f1"),
        "exact_match": record_errors["exact_match"] / len(truth),
        "hamming_loss": float((predicted != truth).mean()),
        "record_errors": record_errors,
        "records_without_predictions": int(np.count_nonzero(~predicted.any(axis=1))),
        "per_label": results,
    }


def verified_metadata(root: Path) -> dict[str, str]:
    for name, digest in METADATA.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"PTB-XL metadata hash mismatch: {name}")
    manifest = (root / "SHA256SUMS.txt").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("PTB-XL 1.0.3 manifest hash mismatch")
    return {name: digest for digest, name in map(str.split, manifest.decode("ascii").splitlines())}


def evaluate(root: Path, model_dir: Path) -> dict:
    checksums = verified_metadata(root)
    cohort = select_cohort(root)
    if (cohort.fold_records, len(cohort.records)) != (2198, 2158):
        raise ValueError("Unexpected PTB-XL 1.0.3 fold-10 cohort size")
    model = OnnxModel(model_dir)
    truth, scores = [], []
    for position, (filename, labels) in enumerate(cohort.records, 1):
        try:
            for extension in (".hea", ".dat"):
                name = filename.with_suffix(extension)
                verified_bytes(root / name, checksums[name.as_posix()])
            prediction = model.predict(samples_from_record(wfdb.rdrecord(str(root / filename))))
        except (ValueError, OSError, KeyError) as error:
            raise ValueError(f"Fold-10 record {position} failed ({type(error).__name__})") from None
        truth.append([label in labels for label in LABELS])
        scores.append([prediction.scores[label] for label in LABELS])
    return {
        "dataset": DATA_VERSION, "fold": 10, "model_version": model.version,
        "model_sha256": MODEL_SHA256, "config_sha256": CONFIG_SHA256,
        "manifest_sha256": MANIFEST_SHA256, "metadata_sha256": METADATA,
        "fold_records": cohort.fold_records, "evaluated_records": len(cohort.records),
        "excluded_without_diagnostic_superclass": cohort.fold_records - len(cohort.records),
        "evaluated_patients": cohort.patients,
        **summarize(truth, scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="PTB-XL directory containing the CSVs, SHA256SUMS.txt and records100")
    parser.add_argument("--model-dir", type=Path, default=Path(".local/model"))
    args = parser.parse_args()
    try:
        report = evaluate(args.dataset, args.model_dir)
    except OSError:
        parser.exit(1, "Evaluation failed: required dataset or model file is missing or unreadable\n")
    except ValueError as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
