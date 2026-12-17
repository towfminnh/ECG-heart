"""Adapt physical WFDB samples to the shared ECG model input order."""

from cardiovision.inference import LEADS


def samples_from_record(record):
    if (
        record.fs != 100 or record.sig_len != 1000
        or record.units != ["mV"] * len(LEADS)
        or len(record.sig_name) != len(LEADS) or set(record.sig_name) != set(LEADS)
        or record.p_signal is None or record.p_signal.shape != (1000, len(LEADS))
    ):
        raise ValueError("Unexpected WFDB signal metadata or shape")
    indexes = [record.sig_name.index(lead) for lead in LEADS]
    return record.p_signal[:, indexes].T
