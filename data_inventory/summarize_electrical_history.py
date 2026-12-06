"""Summarize short and extended history on the existing electrical row clock."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


AUDIT = Path(__file__).resolve().parent / "milestone_20261205"
SOURCE = AUDIT / "LC0190125011_electrical_windows.csv"
OUT = AUDIT / "raw_index_v2"
HISTORY_BINS = 16
ROWS_PER_BIN = 10_000
FIELDS = ("mean_current_as_stored", "mean_voltage_as_stored", "mean_paired_row_product")


def main():
    table = pd.read_csv(SOURCE)
    first = table["first_row_1based"].to_numpy()
    last = table["last_row_1based"].to_numpy()
    if (len(table) < HISTORY_BINS or first[0] != 1 or np.any(last - first + 1 != ROWS_PER_BIN)
            or np.any(first[1:] != last[:-1] + 1)):
        raise ValueError("History audit requires contiguous complete raw row bins")
    inputs = table[list(FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(inputs).all():
        raise ValueError("History bin means must be finite")
    windows = np.lib.stride_tricks.sliding_window_view(inputs, HISTORY_BINS, axis=0)
    observed = windows[:, :, -1]
    past = windows[:, :, :-1].mean(axis=2)
    delta = np.abs(observed - past)
    result = pd.DataFrame(dict(first_history_row_1based=first[:len(windows)],
                               cutoff_row_1based=last[HISTORY_BINS - 1:]))
    for index, field in enumerate(FIELDS):
        result[field + "_current_bin"] = observed[:, index]
        result[field + "_previous_15_bins"] = past[:, index]
    result.to_csv(OUT / "LC0190125011_history_rows.csv", index=False, float_format="%.8g")
    median, p95 = np.quantile(delta, [0.5, 0.95], axis=0)
    summary = dict(evidence="electrical_row_clock_only; no image, event or measured timing association",
                   seam_id="LC0190125011", bins_per_history=HISTORY_BINS, rows_per_bin=ROWS_PER_BIN,
                   anchors=len(result), nominal_history_s_if_100khz=HISTORY_BINS * ROWS_PER_BIN / 100_000,
                   absolute_current_bin_minus_previous_15={field: dict(median=float(median[i]), p95=float(p95[i]))
                                                           for i, field in enumerate(FIELDS)})
    (OUT / "LC0190125011_history_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
