"""GeoSpec 1D export readers and explicitly hypothetical marginal couplings."""

import csv
import hashlib
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines_from(path):
    if zipfile.is_zipfile(path):
        from odf import teletype
        from odf.opendocument import load
        from odf.table import Table, TableCell, TableRow

        table = load(str(path)).spreadsheet.getElementsByType(Table)[0]
        lines = []
        for row in table.getElementsByType(TableRow):
            cells = [
                teletype.extractText(c).strip() or c.getAttribute("value") or ""
                for c in row.getElementsByType(TableCell)
            ]
            lines.append("\t".join(cells).rstrip())
        return lines
    return Path(path).read_text(encoding="utf-8-sig").splitlines()


def parse_rows(path, ncols):
    rows = []
    for lineno, line in enumerate(lines_from(path), 1):
        line = line.strip()
        if line.startswith('"') and line.endswith('"') and line.count('"') == 2:
            line = line[1:-1]
        if not line:
            continue
        fields = next(csv.reader([line], delimiter="\t"))
        if len(fields) == 1:
            fields = next(csv.reader([line]))
        if len(fields) != ncols:
            if rows:
                raise ValueError(f"Line {lineno}: expected {ncols} columns.")
            continue
        try:
            rows.append([float(v.strip()) for v in fields])
        except ValueError:
            if rows:
                raise ValueError(f"Line {lineno}: invalid numerical measurement.")
    a = np.asarray(rows, float)
    if a.ndim != 2 or a.shape[0] < 3 or not np.all(np.isfinite(a)):
        raise ValueError("Insufficient, missing or non-finite measurements.")
    return a


def read_porosity(path):
    a = parse_rows(path, 3)
    return spectrum(a)


def spectrum(a):
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Invalid spectrum")
    if not 0 < a[:, 1].sum() < np.inf:
        raise ValueError("Empty or overflowing spectrum")
    if np.any(a[:, 0] <= 0) or np.any(np.diff(a[:, 0]) <= 0) or np.any(a[:, 1] < 0):
        raise ValueError("Invalid relaxation times or incremental porosity.")
    if not np.allclose(np.cumsum(a[:, 1]), a[:, 2], rtol=2e-4, atol=1e-8):
        raise ValueError("Cumulative porosity inconsistent with incremental porosity.")
    return {"time_ms": a[:, 0], "incremental": a[:, 1], "cumulative": a[:, 2]}


def read_signal(path):
    a = parse_rows(path, 4)
    return signal_data(a)


def signal_data(a):
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Invalid signal")
    if np.any(np.diff(a[:, 0]) <= 0) or not np.allclose(
        a[:, 0], a[:, 2], rtol=1e-6, atol=1e-6
    ):
        raise ValueError("Time axes not increasing or real/imaginary time mismatch.")
    return {"time_ms": a[:, 0], "real": a[:, 1], "imag": a[:, 3]}


def coupling(t1, t2, method="rank", smooth=None):
    p = np.asarray(t1["incremental"], float)
    q = np.asarray(t2["incremental"], float)
    # Legacy smooth argument is ignored. Only the renderer may blur a map.
    for v in (p, q):
        if v.ndim != 1 or (v < 0).any() or not np.isfinite(v.sum()):
            raise ValueError("Invalid mass")
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("Empty relaxation distribution.")
    p = p / p.sum()
    q = q / q.sum()
    if method == "independent":
        return np.outer(p, q)
    if method not in ("rank", "mixture"):
        raise ValueError("Unknown pairing assumption.")
    pc = np.r_[0, np.cumsum(p)]
    qc = np.r_[0, np.cumsum(q)]
    j = np.maximum(
        0,
        np.minimum(pc[1:, None], qc[None, 1:])
        - np.maximum(pc[:-1, None], qc[None, :-1]),
    )
    if method == "mixture":
        j = (j + np.outer(p, q)) / 2
    return j


def contour_mass(j, percent):
    """Inclusive superlevel set of raw bin masses, including disconnected islands."""
    if (
        not 0 < percent <= 100
        or not np.isfinite(j).all()
        or np.any(j < 0)
        or j.max() <= 0
    ):
        raise ValueError("Invalid model or threshold")
    mask = j >= j.max() * (percent / 100)
    return 100 * j[mask].sum() / j.sum(), mask


def summary(v):
    x = v["time_ms"]
    w = v["incremental"] / v["incremental"].sum()
    peaks = find_peaks(w, prominence=0.05 * w.max())[0]
    return dict(
        mean_ms=w @ x,
        geometric_mean_ms=np.exp(w @ np.log(x)),
        median_ms=x[np.searchsorted(w.cumsum(), 0.5)],
        mode_ms=x[w.argmax()],
        sd_ms=np.sqrt(w @ ((x - w @ x) ** 2)),
    ), peaks


def region_fraction(j, t1_ms, t2_ms, bounds):
    x0, x1, y0, y1 = bounds
    ix = (t2_ms >= min(x0, x1)) & (t2_ms <= max(x0, x1))
    iy = (t1_ms >= min(y0, y1)) & (t1_ms <= max(y0, y1))
    if not ix.any() or not iy.any():
        raise ValueError("No grid-cell centers in selected area.")
    return float(j[np.ix_(iy, ix)].sum() / j.sum()), (ix, iy)


def fit_1d(kind, time_ms, real, alpha=0.01, bins=35):
    """Exploratory NNLS ridge 1D-ILT; T1 assumes ideal inversion recovery, T2 CPMG."""
    from scipy.optimize import lsq_linear

    if kind not in ("T1", "T2"):
        raise ValueError("Kind must be T1 or T2.")
    t = np.asarray(time_ms, float) / 1000
    s = np.asarray(real, float)
    if (
        len(t) < 3
        or len(s) != len(t)
        or not np.all(np.isfinite(s))
        or np.any(t <= 0)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid 1D signal times or amplitudes.")
    flipped = (
        np.mean(s[-max(3, len(s) // 5) :]) < 0
        if kind == "T1"
        else np.mean(s[: max(3, len(s) // 20)]) < 0
    )
    if flipped:
        s = -s
    grid = np.geomspace(max(t[0] / 5, 1e-6), t[-1] * 5, bins)
    kernel = np.exp(-t[:, None] / grid[None, :])
    if kind == "T1":
        kernel = 1 - 2 * kernel
    scale = max(np.linalg.norm(kernel, ord="fro") / np.sqrt(bins), 1e-12)
    k = kernel / scale
    fit = lsq_linear(
        np.vstack((k, np.sqrt(alpha) * np.eye(bins))),
        np.r_[s, np.zeros(bins)],
        bounds=(0, np.inf),
        max_iter=500,
    )
    amps = fit.x / scale
    pred = kernel @ amps
    return {
        "relaxation_ms": grid * 1000,
        "amplitude": amps,
        "time_ms": np.asarray(time_ms, float),
        "measured_fit_channel": s,
        "fitted": pred,
        "polarity_reversed": bool(flipped),
        "relative_residual": float(
            np.linalg.norm(s - pred) / max(np.linalg.norm(s), 1e-12)
        ),
        "solver_success": bool(fit.success),
        "alpha": alpha,
    }
