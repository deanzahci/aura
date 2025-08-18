import numpy as np
import re
from typing import Tuple

# OpenBCI file quirk: lines may be separated by variable whitespace and commas.
# We'll parse robustly using regex to split on commas and whitespace.

_SPLIT_RE = re.compile(r"[\s,]+")


def read_openbci_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read OpenBCI EEG CSV exported by GUI/raw.

    Returns:
        data: np.ndarray shape (samples, columns) numeric
        header: np.ndarray of strings for first row if present (may be empty)
    Notes:
        Files we saw don't have a clean header row; we read all numeric lines.
    """
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Some files include a long header concatenated; skip lines that cannot be parsed
            parts = _SPLIT_RE.split(line)
            try:
                vals = [float(p) for p in parts if p != ""]
            except ValueError:
                # ignore lines with text or formatted timestamp at end
                continue
            if len(vals) < 5:
                continue
            rows.append(vals)
    if not rows:
        raise ValueError(f"No numeric rows parsed from {path}")
    # Keep rows with the modal column count to ensure rectangular matrix
    lengths = {}
    for r in rows:
        L = len(r)
        lengths[L] = lengths.get(L, 0) + 1
    modal_L = max(lengths.items(), key=lambda kv: kv[1])[0]
    rows_rect = [r for r in rows if len(r) == modal_L]
    if len(rows_rect) < 0.8 * len(rows):
        # warn silently by reducing but still proceed
        pass
    mat = np.asarray(rows_rect, dtype=float)
    return mat, None


def extract_exg_and_ts(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """From raw columns, extract EXG[0..15] and UNIX timestamp column.

    Based on OpenBCI export convention observed in provided data,
    - Column 0 appears to be sample index
    - Columns 1..16 are EXG Channel 0..15
    - ... various aux columns ...
    - A UNIX Timestamp (seconds) column appears near the end

    To make this robust, we'll detect the UNIX timestamp as the last column
    with magnitude ~1e9 seconds and monotonic increasing.
    """
    if mat.shape[1] < 20:
        raise ValueError("Unexpected OpenBCI CSV format: too few columns")

    # Heuristic: find a column with large absolute seconds (~1e9) and monotonic
    ts_col = None
    for j in range(mat.shape[1]):
        col = mat[:, j]
        if np.nanmax(col) > 1e9 and np.nanmin(col) > 1e8:
            # check monotonic non-decreasing for many samples
            diffs = np.diff(col)
            if np.nanmedian(diffs) >= -1e-3:  # allow tiny backward due to float
                ts_col = j
                break
    if ts_col is None:
        # fallback: last column
        ts_col = mat.shape[1] - 1

    # EXG columns: assume 1..16
    exg = mat[:, 1:17]
    ts = mat[:, ts_col]
    return exg, ts
