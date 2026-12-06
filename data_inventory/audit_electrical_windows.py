"""Audit LC0190125011 row-clock electrical features without camera alignment."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import re
import warnings

import numpy as np


SAMPLES_PER_WINDOW = 10_000
WINDOWS_PER_BLOCK = 32
NOMINAL_SAMPLE_RATE = 100_000
FEATURE_COLUMNS = (
    "first_row_1based", "last_row_1based", "nominal_end_s_from_first_row",
    "mean_current_as_stored", "std_current_as_stored", "mean_voltage_as_stored",
    "std_voltage_as_stored", "mean_paired_row_product", "product_of_window_means",
)
NON_VALUE = re.compile(rb"^\s*$|[^0-9+eE. \t\r\n-]", re.MULTILINE)


def parse_block(lines, channel, completed_rows):
    payload = b"".join(lines)
    if NON_VALUE.search(payload.rstrip(b"\r\n")):
        raise ValueError(f"Blank or nonnumeric row in {channel} after row {completed_rows}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        data = np.fromstring(payload, sep=" ", dtype=np.float64)
    if len(data) != len(lines) or not np.isfinite(data).all():
        raise ValueError(f"Invalid numeric block in {channel} after row {completed_rows}")
    return data


def audit(current_path, voltage_path, output):
    if output.exists():
        raise FileExistsError(output)
    n = 0
    min_i = min_v = np.inf
    max_i = max_v = -np.inf
    above_nominal_range = negative_product_rows = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".csv.partial")
    with current_path.open("rb") as current_file, voltage_path.open("rb") as voltage_file, \
            temp.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(FEATURE_COLUMNS)
        rows_per_block = WINDOWS_PER_BLOCK * SAMPLES_PER_WINDOW
        while True:
            current_lines = list(islice(current_file, rows_per_block))
            voltage_lines = list(islice(voltage_file, rows_per_block))
            if len(current_lines) != len(voltage_lines):
                raise ValueError(f"Channel files have different row counts after row {n}")
            if not current_lines:
                break
            current = parse_block(current_lines, "current", n)
            voltage = parse_block(voltage_lines, "voltage", n)
            product = current * voltage
            if not np.isfinite(product).all():
                raise ValueError(f"Nonfinite paired row product after row {n}")
            min_i, max_i = min(min_i, current.min()), max(max_i, current.max())
            min_v, max_v = min(min_v, voltage.min()), max(max_v, voltage.max())
            above_nominal_range += int((abs(current) > 500).sum())
            negative_product_rows += int((product < 0).sum())
            full = len(current) // SAMPLES_PER_WINDOW * SAMPLES_PER_WINDOW
            i_windows = current[:full].reshape(-1, SAMPLES_PER_WINDOW)
            v_windows = voltage[:full].reshape(-1, SAMPLES_PER_WINDOW)
            p_windows = product[:full].reshape(-1, SAMPLES_PER_WINDOW)
            mean_i, mean_v = i_windows.mean(axis=1), v_windows.mean(axis=1)
            for j, features in enumerate(zip(mean_i, i_windows.std(axis=1),
                                             mean_v, v_windows.std(axis=1),
                                             p_windows.mean(axis=1), mean_i * mean_v)):
                first = n + j * SAMPLES_PER_WINDOW + 1
                last = first + SAMPLES_PER_WINDOW - 1
                writer.writerow([first, last, f"{(last - 1) / NOMINAL_SAMPLE_RATE:.5f}",
                                 *(f"{v:.8g}" for v in features)])
            n += len(current)
    if not n:
        raise ValueError("Empty electrical files")
    temp.replace(output)
    summary = dict(
        paired_rows=n, sample_rate_hz_assumed=NOMINAL_SAMPLE_RATE,
        complete_windows=n // SAMPLES_PER_WINDOW, remaining_rows=n % SAMPLES_PER_WINDOW,
        current_extrema=[float(min_i), float(max_i)], voltage_extrema=[float(min_v), float(max_v)],
        current_rows_outside_stated_500a_range=above_nominal_range,
        negative_paired_row_product=negative_product_rows,
        evidence="file row index only; sampling rate, physical units and channel synchronization unverified",
    )
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("voltage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.current, args.voltage, args.output)
