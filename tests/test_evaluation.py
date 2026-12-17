import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cardiovision.evaluation import select_cohort, summarize
from cardiovision.inference import LABELS


def write_cohort(directory, extra=()):
    (directory / "scp_statements.csv").write_text(
        ",diagnostic,diagnostic_class\nA,1.0,NORM\nB,1.0,MI\nC,,HYP\nD,1.0,MI\n"
    )
    with (directory / "ptbxl_database.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ecg_id", "patient_id", "strat_fold", "filename_lr", "scp_codes"])
        writer.writerows([
            (1, "1.0", 8, "records100/00000/00001_lr", "{'A': 100}"),
            (2, 2, 9, "records100/00000/00002_lr", "{'B': 100}"),
            (3, 3, 10, "records100/00000/00003_lr", "{'A': 0, 'B': 25, 'C': 100, 'D': 50}"),
            (4, 3, 10, "records100/00000/00004_lr", "{'unknown': 100}"),
            *extra,
        ])


def test_selects_only_fold_10_with_diagnostic_classes_and_preserves_zero_likelihood(tmp_path):
    write_cohort(tmp_path)

    cohort = select_cohort(tmp_path)

    assert cohort.fold_records == 2
    assert cohort.patients == 1
    assert cohort.records == [(Path("records100/00000/00003_lr"), ("NORM", "MI"))]


@pytest.mark.parametrize(("row", "message"), [
    ((5, 1, 10, "records100/00000/00005_lr", "{}"), "Patient overlap"),
    ((5, 5, 10, "../outside", "{'A': 100}"), "Invalid low-resolution path"),
    ((3, 5, 10, "records100/00000/00005_lr", "{'A': 100}"), "Duplicate ECG"),
    ((5, 5, 11, "records100/00000/00005_lr", "{'A': 100}"), "Invalid patient or fold"),
    ((5, 5, 10, "records100/00000/00005_lr", "[]"), "Invalid SCP codes"),
])
def test_rejects_invalid_cohort_metadata(tmp_path, row, message):
    write_cohort(tmp_path, [row])
    with pytest.raises(ValueError, match=message):
        select_cohort(tmp_path)


def test_multilabel_metrics_account_for_ties_and_frozen_thresholds():
    truth = np.array([[1, 1, 0, 0, 1], [0, 0, 1, 1, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]])
    scores = np.array([
        [.9, .25, .1, .1, .1],
        [.45, .24, .40, .40, .1],
        [.45, .25, .1, .1, .1],
        [.1, .24, .40, .40, .1],
    ])

    report = summarize(truth, scores)

    assert tuple(report["per_label"]) == LABELS
    norm = report["per_label"]["NORM"]
    assert norm["auroc"] == pytest.approx(0.875)
    assert norm["average_precision"] == pytest.approx(5 / 6)
    assert (norm["support"], norm["tp"], norm["fp"], norm["fn"], norm["tn"]) == (2, 2, 1, 0, 1)
    assert norm["f1"] == pytest.approx(0.8)
    assert report["per_label"]["HYP"]["fn"] == 2
    assert report["hamming_loss"] == pytest.approx(3 / 20)
    assert report["exact_match"] == pytest.approx(1 / 4)
    assert report["macro_f1"] == pytest.approx(0.76)
    assert report["macro_auroc"] == pytest.approx(0.875)
    assert report["records_without_predictions"] == 0
    assert report["record_errors"] == {"exact_match": 1, "extra_only": 1, "missing_only": 2, "extra_and_missing": 0}


@pytest.mark.parametrize("scores", [
    np.ones((2, 4)),
    np.full((2, 5), np.nan),
    np.full((2, 5), 1.1),
])
def test_rejects_invalid_scores(scores):
    with pytest.raises(ValueError, match="Invalid evaluation arrays"):
        summarize(np.ones((2, 5)), scores)


def test_undefined_ranking_metrics_are_explicit():
    report = summarize(np.array([[0, 1, 0, 1, 0]]), np.zeros((1, 5)))
    assert report["macro_auroc"] is None
    assert report["per_label"]["MI"]["average_precision"] == 1.0
    assert report["per_label"]["NORM"]["average_precision"] is None
    assert report["records_without_predictions"] == 1


def test_waveform_adapter_remaps_leads_and_rejects_duplicate_names():
    from types import SimpleNamespace

    from cardiovision.inference import LEADS
    from cardiovision.recording import samples_from_record

    record = SimpleNamespace(
        fs=100, sig_len=1000, units=["mV"] * 12, sig_name=list(reversed(LEADS)),
        p_signal=np.tile(np.arange(12), (1000, 1)),
    )
    assert samples_from_record(record)[:, 0].tolist() == list(reversed(range(12)))
    record.sig_name[0] = record.sig_name[1]
    with pytest.raises(ValueError, match="Unexpected WFDB"):
        samples_from_record(record)


def test_extra_and_missing_labels_are_counted_on_the_same_record():
    report = summarize([[1, 0, 0, 0, 0]], [[0, 1, 0, 0, 0]])
    assert report["record_errors"] == {
        "exact_match": 0, "extra_only": 0, "missing_only": 0, "extra_and_missing": 1,
    }


def test_cli_rejects_modified_metadata_without_emitting_a_report(tmp_path):
    write_cohort(tmp_path)
    process = subprocess.run(
        [sys.executable, "-m", "cardiovision.evaluation", str(tmp_path)],
        capture_output=True, text=True, timeout=20,
    )
    assert process.returncode == 1
    assert process.stdout == ""
    assert "PTB-XL metadata hash mismatch: ptbxl_database.csv" in process.stderr


@pytest.mark.skipif(not os.environ.get("CARDIO_FOLD10_DIR"), reason="public Fold-10 files are not staged")
def test_real_fold10_cli_reports_publisher_parity_and_consistent_counts():
    directory = os.environ["CARDIO_FOLD10_DIR"]
    process = subprocess.run(
        [sys.executable, "-m", "cardiovision.evaluation", directory],
        capture_output=True, text=True, timeout=120, check=True,
    )
    report = json.loads(process.stdout)

    assert (report["fold_records"], report["evaluated_records"], report["evaluated_patients"]) == (2198, 2158, 1877)
    assert report["excluded_without_diagnostic_superclass"] == 40
    assert report["macro_auroc"] == pytest.approx(0.9247, abs=0.00005)
    assert report["macro_f1"] == pytest.approx(0.7454, abs=0.00005)
    assert report["macro_average_precision"] == pytest.approx(0.82234, abs=0.00001)
    assert sum(report["record_errors"].values()) == 2158
    assert report["records_without_predictions"] == 20
    for label, support in zip(LABELS, (963, 550, 521, 496, 262), strict=True):
        counts = report["per_label"][label]
        assert counts["tp"] + counts["fn"] == support == counts["support"]
        assert sum(counts[key] for key in ("tp", "fp", "fn", "tn")) == 2158
    assert not {"records", "predictions", "scores", "patient_id"} & report.keys()
